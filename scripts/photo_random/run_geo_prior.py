"""Refit the selected V7 position model and V10 fusion on the released photo-random split.

The fixed Swiss LV95 grid comes from cell 7 of Region_Class_v5_environment_matching:
5 km centers in row-major order, covered by the union of the 26 canton boundaries
(ne_admin1_ch.gpkg SHA256 c3d34422a4d633267d0379efd4a5e60bfcc3e4f8fa4a1163f0b5ca3a61075fd4).
No photographic data is used to construct these candidates.
"""
import argparse
import gzip
import hashlib
import json
import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from pyproj import Transformer
from scipy.spatial import cKDTree
from scipy.spatial.distance import cdist
from torch import nn
from torch.nn import functional as F

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from models.geo_prior_fusion.geo_prior_matching import PRIOR_RADIUS_M, TEMPERATURE, soft_targets

HERE = Path(__file__).resolve().parent
RELEASE = ROOT / "data/splits/photo_random_v1"
T5_RESULTS = ROOT / "experiments/2026-12-11-photo-random-t5"
LAMBDAS = (0., .25, .5, 1., 2., 4., 8., 16.)
SIGNALS = ("coarse_concentration", "visual_margin", "disagreement_km")
GRID_HASH = "cf0b9fce809ba38ea5c8bdc53a8ec8e4ddb935d829f3081fc54480e33efc11de"


def file_hash(path):
    digest = hashlib.sha256()
    with path.open("rb") as reader:
        for block in iter(lambda: reader.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def ids_hash(ids):
    return hashlib.sha256(np.asarray(ids, dtype="<i8").tobytes()).hexdigest()


def atomic(path, write):
    temp = path.with_name(path.name + ".tmp")
    with temp.open("wb") as handle:
        write(handle)
    temp.replace(path)


def write_csv_gzip(path, table):
    # Replaying the same run yields identical ranking bytes for downstream V22 resumption.
    def write(handle):
        with gzip.GzipFile(filename="", mode="wb", fileobj=handle, mtime=0) as zipped:
            table.to_csv(zipped, index=False)
    atomic(path, write)


def save_json(path, values):
    atomic(path, lambda handle: handle.write(json.dumps(values, indent=2, allow_nan=False).encode()))


def release_for_encoder(encoder_sha):
    """Both runs use the same frozen assignment, but different available photo IDs."""
    current = ROOT / "results/photo_random_v2/t5_reranker"
    receipt = json.loads((current / "refit_receipt.json").read_text())
    if encoder_sha == receipt["encoder_sha256"]:
        return ROOT / "datasets/photo_random_v2", current
    previous = (T5_RESULTS / "SHA256SUMS").read_text().splitlines()
    if any(row.endswith("encoder/model.safetensors") and row.split()[0] == encoder_sha
           for row in previous):
        return RELEASE, T5_RESULTS
    raise ValueError("Expected a published CLIP encoder for photo_random_v1 or photo_random_v2")


def read_inputs(data_root, splits):
    features = data_root / "features"
    paths = {"features_sha256": features / "clip_vitl14.npy",
             "feature_ids_sha256": features / "clip_vitl14_ids.npy",
             "metadata_sha256": data_root / "meta/smapshot.parquet", "split_sha256": splits}
    receipt = json.loads((features / "refit_receipt.json").read_text())
    dataset, scores = release_for_encoder(receipt["encoder_sha256"])
    release = json.loads((dataset / "summary.json").read_text())
    if receipt["split_sha256"] != release.get("source_manifest_sha256", release["manifest_sha256"]):
        raise ValueError("Expected the frozen assignment used by the published encoder")
    for key, path in paths.items():
        if file_hash(path) != receipt[key]:
            raise ValueError(f"{key} disagrees with the refitted CLIP receipt")
    cache_ids = np.load(paths["feature_ids_sha256"], allow_pickle=False)
    cache = np.load(paths["features_sha256"], mmap_mode="r", allow_pickle=False)
    if (cache_ids.ndim != 1 or cache_ids.dtype.kind != "i" or not pd.Index(cache_ids).is_unique
            or cache.shape != (len(cache_ids), 768)):
        raise ValueError("Expected one 768-D CLIP row per unique, integer photo ID")
    manifest = pd.read_csv(splits, usecols=["id", "split", "is_synthetic", "source_group"]).set_index("id")
    if not manifest.index.is_unique or not pd.Index(cache_ids).isin(manifest.index).all():
        raise ValueError("The feature cache contains IDs outside the released manifest")
    rows = manifest.loc[cache_ids].copy()
    rows["feature_row"] = np.arange(len(cache_ids))
    rows = rows.loc[rows.index > 0].sort_index()
    if not rows.is_synthetic.eq(0).all() or rows.groupby("source_group").split.nunique().max() != 1:
        raise ValueError("Expected only real photos, with each source group confined to one split")
    metadata = pd.read_parquet(paths["metadata_sha256"], columns=["id", "latitude", "longitude"]).set_index("id")
    if not metadata.index.is_unique:
        raise ValueError("Photo metadata contains duplicate IDs")
    rows = rows.join(metadata, how="left")
    roles = {"train": receipt["fit_train_ids_sha256"], "val": receipt["validation_ids_sha256"],
             "test_in": json.loads((scores / "report_metrics.json").read_text())["test_ids_sha256"]}
    if set(rows.split.unique()) != set(roles):
        raise ValueError("Expected the three photo-random roles")
    for role, digest in roles.items():
        actual = rows.loc[rows.split.eq(role)]
        expected = release["counts"]["roles"][role]
        if (ids_hash(actual.index) != digest or len(actual) != expected["with_cached_features"]
                or digest != expected.get("ids_sha256", digest)):
            raise ValueError(f"Real {role} IDs differ from the official T5 cohort")
    xy = Transformer.from_crs(4326, 2056, always_xy=True).transform(rows.longitude, rows.latitude, errcheck=True)
    rows["x"], rows["y"] = xy
    if not np.isfinite(rows[["x", "y"]]).all(axis=None):
        raise ValueError("Nonfinite LV95 photo position")
    return rows.reset_index(), cache, {key: receipt[key] for key in (*paths, "encoder_sha256")}


def coordinate_basis(xy):
    directions = np.random.default_rng(1729).normal(size=(4, 16, 2))
    directions /= np.linalg.norm(directions, axis=2, keepdims=True)
    centered = np.asarray(xy) - np.array([2600000., 1200000.])
    wavelengths = np.array([5000., 15000., 50000., 150000.])
    phase = 2 * np.pi * np.einsum("nd,ksd->nks", centered, directions) / wavelengths[None, :, None]
    return np.concatenate([centered / 100000, np.sin(phase).reshape(len(xy), -1),
                           np.cos(phase).reshape(len(xy), -1)], axis=1).astype(np.float32)


class GridModel(nn.Module):
    def __init__(self, xy):
        super().__init__()
        self.image_mlp = nn.Sequential(nn.Linear(768, 768), nn.ReLU(), nn.Linear(768, 512))
        self.query_position = nn.Linear(512, 128)
        self.position_encoder = nn.Sequential(nn.Linear(130, 256), nn.ReLU(), nn.Linear(256, 128))
        self.register_buffer("coordinates", torch.from_numpy(coordinate_basis(xy)))

    def encode_grid(self):
        return F.normalize(self.position_encoder(self.coordinates))

    def forward(self, features, grid=None):
        grid = self.encode_grid() if grid is None else grid
        return F.normalize(self.query_position(self.image_mlp(features))) @ grid.T / TEMPERATURE


def features_at(cache, indices, device):
    values = np.asarray(cache[indices], dtype=np.float32)
    if not np.isfinite(values).all() or np.any(~values.any(axis=1)):
        raise ValueError("Nonfinite or zero CLIP feature")
    return torch.from_numpy(values).to(device)


def train_grid(rows, cache, xy, out, device, epochs, signature):
    torch.manual_seed(42)
    model = GridModel(xy).to(device)
    optim = torch.optim.AdamW(model.parameters(), lr=2e-4, weight_decay=1e-3)
    train = rows[rows.split.eq("train")]
    val = rows[rows.split.eq("val")]
    train_rows, val_rows = train.feature_row.to_numpy(), val.feature_row.to_numpy()
    targets, weights = soft_targets(train[["x", "y"]].to_numpy(), xy)
    targets = torch.as_tensor(targets, dtype=torch.long, device=device)
    weights = torch.as_tensor(weights, dtype=torch.float32, device=device)
    best = math.inf
    history = []
    path = out / "v7_latest.pt"
    if path.exists():
        state = torch.load(path, map_location=device, weights_only=True)
        if state["signature"] != signature:
            raise ValueError("Checkpoint belongs to another run")
        model.load_state_dict(state["weights"])
        optim.load_state_dict(state["optimizer"])
        best, history = state["best"], state["history"]
    for epoch in range(len(history), epochs):
        order = np.random.default_rng(42 + epoch).permutation(len(train))
        model.train()
        for start in range(0, len(order), 256):
            batch = order[start:start + 256]
            optim.zero_grad(set_to_none=True)
            scores = model(features_at(cache, train_rows[batch], device))
            ix = torch.as_tensor(batch, device=device)
            loss = -(scores.log_softmax(1).gather(1, targets[ix]) * weights[ix]).sum(1).mean()
            if not torch.isfinite(loss):
                raise FloatingPointError("V7 training loss is nonfinite")
            loss.backward()
            optim.step()
        model.eval()
        with torch.inference_mode():
            grid = model.encode_grid()
            winners = [model(features_at(cache, val_rows[st:st + 256], device), grid).argmax(1).cpu().numpy()
                       for st in range(0, len(val), 256)]
        km = np.linalg.norm(xy[np.concatenate(winners)] - val[["x", "y"]].to_numpy(), axis=1) / 1000.
        median = float(np.median(km))
        history.append({"epoch": epoch + 1, "validation_median_km": median})
        if median < best:
            best = median
            atomic(out / "v7_best.pt", lambda h: torch.save(dict(weights=model.state_dict(), signature=signature,
                    epoch=epoch + 1, validation_median_km=median), h))
        atomic(path, lambda h: torch.save(dict(weights=model.state_dict(), optimizer=optim.state_dict(),
                best=best, history=history, signature=signature), h))
        save_json(out / "v7_history.json", history)
        print(f"V7 epoch {epoch+1}/{epochs}, val median {median:.3f} km", flush=True)
    selected = torch.load(out / "v7_best.pt", map_location=device, weights_only=True)
    if selected["signature"] != signature:
        raise ValueError("Best checkpoint belongs to another run")
    model.load_state_dict(selected["weights"])
    return model.eval()


def validation_partition(ids):
    return np.array([int.from_bytes(hashlib.sha256(f"104729:{int(i)}".encode()).digest()[:8],
                                    "big") / 2**64 < .7 for i in ids])


def weights_for(policy, signals):
    if policy["kind"] == "constant":
        return np.full(len(signals), policy["weight"])
    return np.where(signals[:, policy["signal_index"]] <= policy["threshold"],
                    policy["low_weight"], policy["high_weight"])


def fit_policy(ids, signals, errors, min_leaf=500):
    tune = validation_partition(ids)
    if not tune.any() or tune.all() or errors.shape != (len(ids), len(LAMBDAS)) or not np.isfinite(errors).all():
        raise ValueError("Invalid validation tuning/check cohorts or candidate errors")
    x, e = signals[tune], errors[tune]

    def objective(km):
        return float(np.median(km)), -float(np.mean(km < 25.))

    fixed = min(range(len(LAMBDAS)), key=lambda j: (*objective(e[:, j]), j))
    candidate = baseline = dict(kind="constant", weight=LAMBDAS[fixed])
    key = (*objective(e[:, fixed]), 0)
    for col, signal in enumerate(SIGNALS):
        for cut in np.unique(np.quantile(x[:, col], [.25, .5, .75])):
            low = x[:, col] <= cut
            if min(low.sum(), (~low).sum()) < min_leaf:
                continue
            for a, lower in enumerate(LAMBDAS):
                for b, higher in enumerate(LAMBDAS):
                    if a == b:
                        continue
                    rank = (*objective(np.where(low, e[:, a], e[:, b])), 1, col, cut, lower, higher)
                    if rank < key:
                        key = rank
                        candidate = dict(kind="stump", signal=signal, signal_index=col, threshold=float(cut),
                                         low_weight=lower, high_weight=higher)
    assigned = np.searchsorted(LAMBDAS, weights_for(candidate, signals[~tune]))
    val = errors[~tune]
    fixed_median = np.median(val[:, fixed])
    alt_median = np.median(val[np.arange(len(val)), assigned])
    gain = float(1 - alt_median / fixed_median) if fixed_median > 0 else 0.
    return dict(fixed=baseline, candidate=candidate, deployed=candidate if gain >= .01 else baseline,
                n_tune=int(tune.sum()), n_check=int((~tune).sum()), check_relative_gain=gain)


class ReferenceBank:
    def __init__(self, train, cache, xy, device):
        self.device = device
        self.vectors = features_at(cache, train.feature_row.to_numpy(), device)
        self.norms = self.vectors.norm(dim=1)
        self.id = train.id.to_numpy()
        self.xy = train[["x", "y"]].to_numpy()
        self.cells = torch.as_tensor(cKDTree(xy).query(self.xy)[1], device=device)
        self.nearby = torch.as_tensor(cdist(xy, xy) <= PRIOR_RADIUS_M, dtype=torch.float32, device=device)
        self.grid = xy

    def rank(self, query, prob, rule=None):
        cosine = (query @ self.vectors.T) / (query.norm(dim=1)[:, None] * self.norms[None, :])
        values, visual = cosine.topk(3, dim=1)
        visual = visual.cpu().numpy()
        disagreement = np.linalg.norm(self.xy[visual[:, 0]] - self.grid[prob.argmax(1).cpu().numpy()], axis=1) / 1000.
        concentration = 1 + (prob * prob.clamp_min(1e-30).log()).sum(1) / math.log(prob.shape[1])
        signals = np.column_stack([concentration.cpu().numpy(), (values[:, 0] - values[:, 1]).cpu().numpy(), disagreement])
        prior = (prob @ self.nearby.T)[:, self.cells].clamp_min_(1e-12).log_()
        cosine.div_(TEMPERATURE)
        if rule is None:
            winners = [visual[:, 0] if weight == 0 else (cosine + weight * prior).argmax(1).cpu().numpy()
                       for weight in LAMBDAS]
        else:
            weight = torch.as_tensor(weights_for(rule, signals), dtype=torch.float32, device=self.device)
            winners = [(cosine + weight[:, None] * prior).argmax(1).cpu().numpy()]
        return (signals, np.column_stack(winners), visual, values[:, 0].cpu().numpy())


@torch.inference_mode()
def rank_split(model, queries, cache, bank, out, tag, batch_size, rule=None):
    saved = []
    ids = queries.id.to_numpy()
    feature_indices = queries.feature_row.to_numpy()
    grid = model.encode_grid()
    # Memory map permits NPZ export without retaining all grid scores in process RAM.
    part = out / f"{tag}_probabilities.part.npy"
    scores = np.lib.format.open_memmap(part, mode="w+", dtype=np.float32, shape=(len(ids), len(bank.grid)))
    for start in range(0, len(ids), batch_size):
        stop = min(start + batch_size, len(ids))
        values = features_at(cache, feature_indices[start:stop], bank.device)
        prob = model(values, grid).softmax(1)
        scores[start:stop] = prob.cpu().numpy()
        saved.append(bank.rank(values, prob, rule))
        if start % (batch_size * 128) == 0:
            print(f"V10 {tag}: {stop}/{len(ids)}", flush=True)
    scores.flush()
    atomic(out / f"{tag}_station_scores.npz", lambda h: np.savez(
        h, ids=ids, scores=scores, candidate_xy=bank.grid, kind=np.array("probabilities")))
    del scores
    part.unlink()
    return tuple(np.concatenate(items) for items in zip(*saved))


def make_ranking(queries, train, output, rule):
    signals, winners, visual, similarities = output
    weights = weights_for(rule, signals)
    if winners.shape[1] == len(LAMBDAS):
        ranked = winners[np.arange(len(winners)), np.searchsorted(LAMBDAS, weights)]
    else:
        ranked = winners[:, 0]
    refs = train.iloc[ranked]
    result = pd.DataFrame({"id": queries.id.to_numpy(), "v10_id": refs.id.to_numpy(), "similarity": similarities,
                           "prior_weight": weights, "pred_x": refs.x.to_numpy(), "pred_y": refs.y.to_numpy(),
                           "lat_pred": refs.latitude.to_numpy(), "lon_pred": refs.longitude.to_numpy()})
    for j in range(3):
        result[f"v2_{j+1}"] = train.id.to_numpy()[visual[:, j]]
    return result


def error_summary(km):
    km = np.asarray(km, dtype=float)
    hits = int((km < 25).sum())
    return dict(n=len(km), mean_km=float(km.mean()) if len(km) else None,
                median_km=float(np.median(km)) if len(km) else None, n_lt_25_km=hits,
                pct_lt_25_km=100 * hits / len(km) if len(km) else None,
                n_le_5_km=int(np.count_nonzero(km <= 5)),
                pct_le_5_km=100 * float(np.mean(km <= 5)) if len(km) else None)


def run(data_root, splits, out, device, epochs=20, batch_size=32):
    if epochs < 1 or batch_size < 1:
        raise ValueError("Epoch and query batch counts must be positive")
    rows, cache, inputs = read_inputs(data_root, splits)
    grid = pd.read_csv(HERE / "swiss_v7_grid.csv").to_numpy(dtype=np.float64)
    if ids_hash(grid) != GRID_HASH:
        raise ValueError("Unexpected V7 Swiss grid")
    out.mkdir(parents=True, exist_ok=True)
    config = dict(method="V7_G0_position_V10", inputs=inputs, grid=GRID_HASH, epochs=epochs,
                  cohorts=rows.split.value_counts().to_dict(), implementation=file_hash(Path(__file__)))
    signature = hashlib.sha256(json.dumps(config, sort_keys=True).encode()).hexdigest()
    if (out / "geo_config.json").exists() and json.loads((out / "geo_config.json").read_text()) != config:
        raise ValueError("Output directory contains a different run")
    save_json(out / "geo_config.json", config)
    completion = out / "geo_complete.json"
    if completion.exists():
        receipt = json.loads(completion.read_text())
        if receipt["signature"] != signature or any(file_hash(out / name) != digest
                                                     for name, digest in receipt["files"].items()):
            raise ValueError("A completed geographic run or one of its artifacts changed")
        print("V7/V10 already complete; verified saved artifacts", flush=True)
        return
    model = train_grid(rows, cache, grid, out, device, epochs, signature)
    train = rows[rows.split.eq("train")].reset_index(drop=True)
    val = rows[rows.split.eq("val")]
    test = rows[rows.split.eq("test_in")]
    bank = ReferenceBank(train, cache, grid, device)
    validation = rank_split(model, val, cache, bank, out, "val", batch_size)
    val_errors = np.linalg.norm(bank.xy[validation[1]] - val[["x", "y"]].to_numpy()[:, None, :], axis=2) / 1000.
    selected = fit_policy(val.id.to_numpy(), validation[0], val_errors)
    save_json(out / "v10_selection.json", selected)
    deployment = selected["deployed"]
    print("V10 selected", deployment, flush=True)
    test_output = rank_split(model, test, cache, bank, out, "test", batch_size, deployment)
    for label, queries, rankings in [("val", val, validation), ("test", test, test_output)]:
        table = make_ranking(queries, train, rankings, deployment)
        write_csv_gzip(out / f"{label}_v10.csv.gz", table)
        km = np.linalg.norm(table[["pred_x", "pred_y"]].to_numpy() - queries[["x", "y"]].to_numpy(), axis=1) / 1000.
        metrics = dict(ids_sha256=ids_hash(table.id), distance="Euclidean LV95 km", full=error_summary(km))
        save_json(out / f"{label}_v10_metrics.json", metrics)
        print(label, metrics["full"], flush=True)
    artifacts = ["v7_best.pt", "v7_history.json", "v10_selection.json"]
    for tag in ("val", "test"):
        artifacts.extend([f"{tag}_v10.csv.gz", f"{tag}_v10_metrics.json", f"{tag}_station_scores.npz"])
    save_json(completion, dict(signature=signature, files={name: file_hash(out / name) for name in artifacts}))


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--data-root", required=True, type=Path)
    cli.add_argument("--splits", type=Path, default=RELEASE / "main.csv.gz")
    cli.add_argument("--out", required=True, type=Path)
    cli.add_argument("--device", default="cuda")
    cli.add_argument("--epochs", type=int, default=20)
    cli.add_argument("--query-batch", type=int, default=32)
    args = cli.parse_args()
    torch.set_num_threads(2)
    torch.set_float32_matmul_precision("highest")
    from filelock import FileLock
    args.out.mkdir(parents=True, exist_ok=True)
    with FileLock(str(args.out / "geo.lock"), timeout=0):
        run(args.data_root, args.splits, args.out, torch.device(args.device), args.epochs, args.query_batch)


if __name__ == "__main__":
    main()
