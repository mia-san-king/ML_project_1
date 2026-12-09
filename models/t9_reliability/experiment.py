"""Compare two frozen-T5 reliability heads at 1% and 5% global coverage."""
import argparse
import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd
import torch
from torch import nn

from models.t8_error import model as t8
from models.t8_error.experiment import OFFICIAL_COUNTS, sha

T9_SCORE = "T9_p5"
REFIT_SCORE = "T8_refit_km"
ORIGINAL_SCORE = "T8_expected_km"
METHODS = {T9_SCORE: False, REFIT_SCORE: True, ORIGINAL_SCORE: True}
RADIUS_KM = 5.
COVERAGES = (.01, .05)
DEFAULT_EPOCHS = (4, 12, 30)
ARCHIVED_T8_PREDICTIONS = "da3b6e3e63948124da9c6bf09ec80eca732b026582c54592c59b16346f35604d"


class HitMLP(t8.ErrorMLP):
    """Same hidden network as T8, with a logit output for the 5 km event."""

    def __init__(self):
        super().__init__()
        self.network[-1] = nn.Identity()


@torch.inference_mode()
def probabilities(head, frame, device="cpu"):
    features = torch.from_numpy(t8._features(frame)).to(device)
    head.to(device).eval()
    output = torch.cat([head(chunk).sigmoid() for chunk in features.split(8192)]).cpu().numpy()
    if not np.isfinite(output).all():
        raise FloatingPointError("Nonfinite T9 probability")
    return output


def load_t9(path):
    payload = torch.load(path, map_location="cpu", weights_only=True)
    if (payload["model"] != "T9" or payload["format_version"] != 1 or
            payload["input_columns"] != list(t8.INPUT_COLUMNS) or payload["radius_km"] != RADIUS_KM):
        raise ValueError("Unexpected T9 checkpoint")
    head = HitMLP()
    head.load_state_dict(payload["state_dict"])
    if (not all(t.isfinite().all() for t in head.state_dict().values())
            or (head.feature_scale <= 0).any() or head.target_scale.item() != 1.):
        raise ValueError("Invalid T9 statistics or parameters")
    return head.eval()


def validate_data(development, official):
    for frame in (development, official):
        if frame.empty or not frame.id.is_unique or frame.id.isna().any() or frame.id.le(0).any():
            raise ValueError("Expected unique positive query IDs")
        t8._features(frame)
        t8._targets(frame)
    if development.id.isin(official.id).any():
        raise ValueError("Development and official query IDs overlap")
    if "cohort" in development and development.cohort.isin(OFFICIAL_COUNTS).any():
        raise ValueError("Development contains an official cohort")
    if "source_group" in development and "source_group" in official:
        if development.source_group.isin(official.source_group.dropna()).any():
            raise ValueError("Development and official source groups overlap")
    if development[t8.TARGET].le(RADIUS_KM).nunique() != 2:
        raise ValueError("Development must include both 5 km hits and misses")


def validation_mask(frame, seed=42):
    """Hold out whole spatial blocks and keep blocks sharing source families together."""
    if frame.block.isna().any():
        raise ValueError("Missing geographic block")
    blocks = frame.block.astype(str)
    parent = {value: value for value in blocks.unique()}

    def representative(value):
        while value != parent[value]:
            parent[value] = parent[parent[value]]
            value = parent[value]
        return value

    if "source_group" in frame:
        if frame.source_group.isna().any():
            raise ValueError("Missing source family")
        pairs = pd.DataFrame({"source": frame.source_group, "block": blocks}).drop_duplicates()
        duplicates = pairs.loc[pairs.source.duplicated(keep=False)]
        for _, group in duplicates.groupby("source", sort=False):
            roots = sorted({representative(block) for block in group.block})
            for root in roots[1:]:
                parent[root] = roots[0]

    components = blocks.map(representative)
    groups = sorted(components.unique())
    if len(groups) < 2:
        raise ValueError("Geographic validation requires disjoint groups")
    size = max(1, round(.2 * len(groups)))
    chosen = np.random.default_rng(seed).choice(groups, size=size, replace=False)
    return components.isin(chosen)


def _selected(rows, score, count):
    return rows.sort_values([score, "id"], ascending=[METHODS[score], True]).head(count)


def coverage_report(rows, fraction):
    count = max(1, round(len(rows) * fraction))
    selections = {}
    result = {"n_population": len(rows), "n_selected": count, "methods": {}}
    for method in METHODS:
        if method not in rows:
            continue
        if not np.isfinite(rows[method].to_numpy()).all():
            raise ValueError(f"Nonfinite ranking score for {method}")
        selected = _selected(rows, method, count)
        selections[method] = selected
        hits = selected[t8.TARGET].le(RADIUS_KM)
        by_cohort = {}
        for cohort, cohort_rows in selected.groupby("cohort", sort=True):
            by_cohort[str(cohort)] = {"n": len(cohort_rows), "hits_5km": int(cohort_rows[t8.TARGET].le(RADIUS_KM).sum())}
        result["methods"][method] = {
            "hits_5km": int(hits.sum()), "precision_5km": float(hits.mean()),
            "median_error_km": float(selected[t8.TARGET].median()), "by_cohort": by_cohort,
        }
    selected_t9 = selections[T9_SCORE]
    selected_t8 = selections[REFIT_SCORE]
    new_hits = int(selected_t9.loc[~selected_t9.id.isin(selected_t8.id), t8.TARGET].le(RADIUS_KM).sum())
    old_hits = int(selected_t8.loc[~selected_t8.id.isin(selected_t9.id), t8.TARGET].le(RADIUS_KM).sum())
    result["paired_T9_minus_T8_refit"] = {
        "overlap": int(selected_t9.id.isin(selected_t8.id).sum()),
        "hits_gained": new_hits, "hits_lost": old_hits, "net_hits": new_hits - old_hits,
    }
    return result


def _fit_t9(frame, epochs, seed, device):
    x = t8._features(frame)
    target = frame[t8.TARGET].le(RADIUS_KM).to_numpy(dtype=np.float32)
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(seed)
        head = HitMLP()
    head.feature_mean.copy_(torch.from_numpy(x.mean(axis=0, dtype=np.float64)))
    scale = x.std(axis=0, dtype=np.float64)
    scale[np.ptp(x, axis=0) == 0] = 1.
    head.feature_scale.copy_(torch.from_numpy(scale))
    head.to(device).train()
    inputs = torch.from_numpy(x).to(device)
    labels = torch.from_numpy(target).to(device)
    optimizer = torch.optim.Adam(head.parameters(), lr=t8.LEARNING_RATE)
    generator = torch.Generator(device="cpu").manual_seed(seed)
    loss_function = nn.BCEWithLogitsLoss()
    for _ in range(epochs):
        for batch in torch.randperm(len(frame), generator=generator).to(device).split(512):
            loss = loss_function(head(inputs[batch]), labels[batch])
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
    return head.eval()


def _fit(frame, score, epochs, seed, device):
    if score == REFIT_SCORE:
        return t8.fit(frame, epochs=epochs, seed=seed, device=device)[0]
    return _fit_t9(frame, epochs, seed, device)


def _score(head, frame, score, device):
    if score == REFIT_SCORE:
        return t8.predict(head, frame, device=device).to_numpy()
    return probabilities(head, frame, device)


def _select(train, validation, score, epochs, seed, device):
    """Compare the same epoch grid on the arithmetic mean of validation precision at both coverages."""
    history = []
    best_metric = -1.
    best_scores = None
    best_epoch = None
    for epoch in epochs:
        head = _fit(train, score, epoch, seed, device)
        values = _score(head, validation, score, device)
        ranked = validation.assign(**{score: values})
        precisions = [float(_selected(ranked, score, max(1, round(len(ranked)*c)))[t8.TARGET].le(RADIUS_KM).mean())
                      for c in COVERAGES]
        metric = float(np.mean(precisions))
        history.append({"epoch": epoch, "precision_at_1pct": precisions[0], "precision_at_5pct": precisions[1]})
        if metric > best_metric:
            best_epoch, best_scores, best_metric = epoch, values, metric
    return best_epoch, best_scores, history


def _counts(rows):
    ordered = np.sort(rows.id.to_numpy(dtype="<i8"))
    return {"n": len(rows), "hits_5km": int(rows[t8.TARGET].le(RADIUS_KM).sum()),
            "ids_sha256": hashlib.sha256(ordered.tobytes()).hexdigest()}


def _reports(rows):
    return {f"{fraction:.0%}": coverage_report(rows, fraction) for fraction in COVERAGES}


def fit_study(development, official, output, *, epochs=DEFAULT_EPOCHS, seed=42, device="cpu", sources=None):
    validate_data(development, official)
    if not epochs or tuple(sorted(set(epochs))) != tuple(epochs) or epochs[0] < 1:
        raise ValueError("Expected strictly increasing positive epoch checkpoints")
    if output.exists():
        raise FileExistsError(f"Use a new output directory: {output}")
    development = development.sort_values("id").reset_index(drop=True)
    mask = validation_mask(development, seed)
    train, validation = development.loc[~mask], development.loc[mask]
    for part in (train, validation):
        if part[t8.TARGET].le(RADIUS_KM).nunique() != 2:
            raise ValueError("Each side of the grouped development split needs both hits and misses")
    valid = validation[["id", "block", t8.TARGET]].copy().assign(cohort="development_validation")
    test = official.loc[:, ["id", "cohort", t8.TARGET, ORIGINAL_SCORE] +
                        [name for name in ("T5_neighbor_id", "T5_lat_pred", "T5_lon_pred") if name in official]].copy()
    selection = {}
    final_heads = {}
    for method in (REFIT_SCORE, T9_SCORE):
        epoch, valid[method], history = _select(train, validation, method, epochs, seed, device)
        selection[method] = {"epoch": epoch, "candidates": history}
        final_heads[method] = _fit(development, method, epoch, seed, device)
        test[method] = _score(final_heads[method], official, method, device)
    result = {
        "protocol": "Both heads use the same 14 frozen-T5 predictors, hidden layers, seed, minibatches, and development rows. "
                    "The regression head minimizes squared error in km. The classifier minimizes binary cross-entropy for a hit within 5 km. "
                    "Rank globally using the score (ascending km or descending hit probability), breaking ties by increasing photo ID.",
        "criterion": "Mean validation precision at 1% and 5% coverage; ties choose the earliest epoch. Both heads refitted on all development rows.",
        "inputs": sources or {}, "feature_columns": list(t8.INPUT_COLUMNS), "seed": seed,
        "development": _counts(development), "selection_training": _counts(train), "selection_validation": _counts(validation),
        "validation_blocks": sorted(validation.block.astype(str).unique().tolist()),
        "selection": selection, "validation": _reports(valid), "official": _reports(test),
        "official_by_cohort": {str(name): _counts(part) for name, part in test.groupby("cohort")},
    }
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output.parent) as temp:
        stage = Path(temp)/"paired_heads"
        stage.mkdir()
        t8.save(final_heads[REFIT_SCORE], stage/"T8.pt")
        torch.save({"model": "T9", "format_version": 1, "input_columns": list(t8.INPUT_COLUMNS),
                    "radius_km": RADIUS_KM, "state_dict": final_heads[T9_SCORE].cpu().state_dict()}, stage/"T9.pt")
        test.to_parquet(stage/"predictions.parquet", index=False)
        valid.to_parquet(stage/"validation.parquet", index=False)
        result["files"] = {p.name: sha(p) for p in sorted(stage.iterdir())}
        (stage/"summary.json").write_text(json.dumps(result, indent=2, allow_nan=False)+"\n", encoding="utf-8")
        stage.rename(output)
    return result


def load_official(path):
    """Pin the same table of historical T5 winners, distances and original T8 estimates."""
    if sha(path) != ARCHIVED_T8_PREDICTIONS:
        raise ValueError("Expected the verified 2026-12-09 official T8 archive")
    archived = pd.read_parquet(path)
    official = archived.loc[archived.role.eq("final_evaluation") & archived.cohort.isin(OFFICIAL_COUNTS)]
    if official.cohort.value_counts().to_dict() != OFFICIAL_COUNTS:
        raise ValueError("Unexpected official T5 cohort counts")
    return official


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("development", "official", "output"):
        parser.add_argument("--"+name, type=Path, required=True)
    parser.add_argument("--epochs", type=int, nargs="+", default=DEFAULT_EPOCHS)
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args()
    development = pd.read_parquet(args.development)
    official = load_official(args.official)
    summary = fit_study(development, official, args.output, epochs=args.epochs, device=args.device,
                        sources={"development_sha256": sha(args.development), "official_file_sha256": sha(args.official),
                                 "experiment_sha256": sha(Path(__file__)), "t8_model_sha256": sha(Path(t8.__file__))})
    for label, metrics in summary["official"].items():
        print(label, {method: stats["hits_5km"] for method, stats in metrics["methods"].items()}, flush=True)


if __name__ == "__main__":
    main()
