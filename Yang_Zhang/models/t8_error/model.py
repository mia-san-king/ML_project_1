"""Fit a nonnegative MLP to the conditional mean of T5's great-circle error in km."""
from numbers import Integral
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd
import torch
from torch import nn

from models.t8_error.diagnostics import DIAGNOSTIC_COLUMNS


WINNER_COLUMNS = ("T5_lat_pred", "T5_lon_pred", "t5_visual_rank", "t5_t3_score", "t5_location_cosine")
INPUT_COLUMNS = (*WINNER_COLUMNS, *DIAGNOSTIC_COLUMNS)
TARGET = "T5_error_km"
HIDDEN = (32, 16)
LEARNING_RATE = 0.001


class ErrorMLP(nn.Module):
    def __init__(self):
        super().__init__()
        self.register_buffer("feature_mean", torch.zeros(len(INPUT_COLUMNS)))
        self.register_buffer("feature_scale", torch.ones(len(INPUT_COLUMNS)))
        self.register_buffer("target_scale", torch.tensor(1.))
        self.network = nn.Sequential(nn.Linear(len(INPUT_COLUMNS), HIDDEN[0]), nn.ReLU(),
                                     nn.Linear(HIDDEN[0], HIDDEN[1]), nn.ReLU(),
                                     nn.Linear(HIDDEN[1], 1), nn.Softplus())

    def forward(self, inputs):
        standardized = (inputs - self.feature_mean) / self.feature_scale
        return self.network(standardized).squeeze(-1) * self.target_scale


def _features(frame):
    missing = set(INPUT_COLUMNS).difference(frame.columns)
    if not frame.columns.is_unique or missing:
        raise ValueError(f"T8 requires distinct columns and all T5 inputs; missing {sorted(missing)}")
    values = frame.loc[:, list(INPUT_COLUMNS)].to_numpy(dtype=np.float32, na_value=np.nan, copy=True)
    if not np.isfinite(values).all():
        raise ValueError("T5 retrieval features must be finite")
    return values


def _targets(frame):
    if frame.empty or TARGET not in frame:
        raise ValueError("Fitting requires at least one T5 error label per training or validation photo")
    values = frame[TARGET].to_numpy(dtype=np.float32, na_value=np.nan, copy=True)
    if not np.isfinite(values).all() or (values < 0).any():
        raise ValueError("T5 error targets must be finite and nonnegative km")
    return values


def _partition(train, validation):
    for frame in (train, validation):
        if "id" in frame and (frame.id.isna().any() or frame.id.duplicated().any()):
            raise ValueError("Each T8 partition must contain unique nonmissing photo IDs")
    for name in ("id", "region"):
        if name in train and name in validation:
            if train[name].isna().any() or validation[name].isna().any() or train[name].isin(validation[name]).any():
                raise ValueError(f"T8 training and geographic validation must have disjoint {name} values")


@torch.inference_mode()
def _outputs(model, features):
    return torch.cat([model(chunk) for chunk in features.split(8192)])


def _rmse(model, features, targets):
    residual = _outputs(model, features) - targets
    rmse = float(residual.square().mean().sqrt())
    if not np.isfinite(rmse):
        raise FloatingPointError("Nonfinite T8 RMSE")
    return rmse


def fit(train, validation=None, *, epochs=80, patience=8, seed=42, device="cpu", batch_size=512):
    """Select the earliest minimum geographic-validation RMSE, or fit exactly epochs on the final pool."""
    for name, value in (("epochs", epochs), ("patience", patience), ("batch_size", batch_size)):
        if isinstance(value, bool) or not isinstance(value, Integral) or value < 1:
            raise ValueError(f"{name} must be a positive integer")
    if validation is not None:
        _partition(train, validation)
    x, y = _features(train), _targets(train)
    mean = x.mean(axis=0, dtype=np.float64)
    scale = x.std(axis=0, dtype=np.float64)
    scale[np.ptp(x, axis=0) == 0] = 1.
    # Initialize on CPU so the same seed specifies the same weights on CPU and CUDA.
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(seed)
        model = ErrorMLP()
    model.feature_mean.copy_(torch.from_numpy(mean))
    model.feature_scale.copy_(torch.from_numpy(scale))
    model.target_scale.fill_(max(1., float(y.mean(dtype=np.float64))))
    model.to(device)
    features = torch.from_numpy(x).to(device)
    targets = torch.from_numpy(y).to(device)
    if validation is not None:
        vx = torch.from_numpy(_features(validation)).to(device)
        vy = torch.from_numpy(_targets(validation)).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=LEARNING_RATE)
    generator = torch.Generator(device="cpu").manual_seed(seed)
    best_score, best_epoch, state, rows = float("inf"), 0, None, []
    for epoch in range(1, epochs + 1):
        model.train()
        indices = torch.randperm(len(train), generator=generator).to(device)
        for batch in indices.split(batch_size):
            residual = (model(features[batch]) - targets[batch]) / model.target_scale
            loss = residual.square().mean()
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
        model.eval()
        row = {"epoch": epoch, "train_rmse_km": _rmse(model, features, targets)}
        rows.append(row)
        if validation is None:
            best_epoch = epoch
            continue
        row["val_rmse_km"] = _rmse(model, vx, vy)
        if row["val_rmse_km"] < best_score:
            best_epoch, best_score = epoch, row["val_rmse_km"]
            state = {key: tensor.detach().cpu().clone() for key, tensor in model.state_dict().items()}
        if epoch - best_epoch >= patience:
            break
    if state is not None:
        model.load_state_dict(state)
    return model.eval(), {"best_epoch": best_epoch, "epochs": rows, "seed": int(seed),
                          "batch_size": int(batch_size), "learning_rate": LEARNING_RATE,
                          "target_scale_km": float(model.target_scale)}


def predict(model, frame, *, device="cpu"):
    """Column order, labels and source metadata do not affect deployment predictions."""
    x = _features(frame)
    values = _outputs(model.to(device).eval(), torch.from_numpy(x).to(device)).cpu().numpy()
    if not np.isfinite(values).all():
        raise FloatingPointError("Nonfinite T8 expected error")
    return pd.Series(values, index=frame.index, name="T5_expected_km")


def predict_one(model, record, *, device="cpu"):
    """Predict one photo from a training-format row or the raw T5 winner plus its diagnostics."""
    row = dict(record)
    for column in WINNER_COLUMNS:
        native = column[3:]  # Native T5 fields omit the T5_/t5_ prefix.
        if column not in row and native in row:
            row[column] = row[native]
    return float(predict(model, pd.DataFrame([row]), device=device).iloc[0])


def save(model, path):
    """Export portable CPU tensors with the exact feature schema and preprocessing buffers."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {"model": "T8", "format_version": 1, "input_columns": list(INPUT_COLUMNS), "hidden": list(HIDDEN),
               "state_dict": {name: tensor.detach().cpu() for name, tensor in model.state_dict().items()}}
    with TemporaryDirectory(dir=path.parent) as temporary:
        staging = Path(temporary) / "T8.pt"
        torch.save(payload, staging)
        staging.replace(path)


def load(path, *, device="cpu"):
    payload = torch.load(path, map_location="cpu", weights_only=True)
    if (payload.get("model") != "T8" or payload.get("format_version") != 1
            or payload.get("input_columns") != list(INPUT_COLUMNS) or payload.get("hidden") != list(HIDDEN)):
        raise ValueError("Incompatible T8 checkpoint format or input schema")
    with torch.random.fork_rng(devices=[]):
        model = ErrorMLP()
    model.load_state_dict(payload["state_dict"], strict=True)
    if (not all(t.isfinite().all() for t in model.state_dict().values())
            or (model.feature_scale <= 0).any() or model.target_scale <= 0):
        raise ValueError("T8 checkpoint contains invalid weights or scales")
    return model.to(device).eval()
