"""Train and evaluate T5 with the photo-random split and its newly refitted CLIP cache.

Input features come from scripts.photo_random.train_clip. The two towers select
checkpoints on a seeded validation subset; the reranker uses all available val
photos. The saved deployment gallery contains only train photos.
"""
import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd
import torch
import yaml
from pyproj import Transformer

from models.geoclip_time.lib.temporal_data import load_temporal_data
from models.geoclip_time.lib.temporal_training import load_temporal_checkpoint, run_training
from models.geoclip_time.scripts.rerank_references import DEFAULT_GAMMAS, _ids_hash, _sha256, dates_to_retrieval_years
from models.t5_reranker.candidates import encode_images, year_scores
from models.t5_reranker.rerank import WEIGHTS, _encode_gallery, _restore_section, _score, choose_candidates
from models.t6_router.region_towers import CONFIG_DIR, CONFIGS
from scripts.augmentation.parent_retrieval import exact_parent_cosine_topk, parent_reference_layout


RELEASE = Path(__file__).resolve().parents[2] / "data/splits/photo_random_v1"
METRIC = "Euclidean distance in CH1903+ / LV95 (EPSG:2056), km"
TO_LV95 = Transformer.from_crs(4326, 2056, always_xy=True)
GPS = ["latitude", "longitude"]
TOP_K = 50


def lv95_km(truth, predicted):
    def projected(coords):
        lat, lon = np.asarray(coords, dtype=np.float64).T
        return np.column_stack(TO_LV95.transform(lon, lat, errcheck=True))

    return np.linalg.norm(projected(truth) - projected(predicted), axis=1) / 1000.


def checkpoint_distance(rows, predicted):
    return lv95_km(rows[GPS], predicted)


def check_cohorts(manifest, ids, receipt):
    roles = ("train", "val", "test_in")
    manifest = manifest.set_index("id")
    real = manifest.loc[manifest.index > 0]
    if (not manifest.index.is_unique or manifest.index.hasnans or 0 in manifest.index
            or manifest[["source_group", "parent_id"]].isna().any().any()
            or not np.array_equal(real.index, real.parent_id) or not real.is_synthetic.eq(0).all()
            or not set(real.split) == set(roles)):
        raise ValueError("Expected real photos and the three official photo-random roles")
    if real.groupby("source_group").split.nunique().ne(1).any():
        raise ValueError("A source group crosses split boundaries")
    if ids.ndim != 1 or ids.dtype.kind != "i" or not pd.Index(ids).is_unique or not np.isin(ids, manifest.index).all():
        raise ValueError("Feature IDs must be unique signed integers in the frozen split")
    selected = manifest.loc[ids]
    variants = selected.loc[selected.index < 0]
    parents = variants.parent_id
    if (not variants.split.eq("train").all() or not variants.is_synthetic.eq(1).all()
            or not np.array_equal(parents, -variants.index) or not parents.isin(selected.index).all()
            or not real.loc[parents, "split"].eq("train").all()
            or not np.array_equal(real.loc[parents, "source_group"], variants.source_group)):
        raise ValueError("Cached variants must belong to their available, approved training parent")
    coverage = {}
    for role in roles:
        actual = selected.index[(selected.split == role) & (selected.index > 0)].to_numpy()
        expected = int(real.split.eq(role).sum())
        if not len(actual):
            raise ValueError(f"No available originals for {role}")
        cohort_hash = _ids_hash(np.sort(actual))
        coverage[role] = {"expected_originals": expected, "available_originals": len(actual),
                          "missing_originals": expected - len(actual), "ids_sha256": cohort_hash}
    for key, role in [("fit_train_ids_sha256", "train"), ("validation_ids_sha256", "val")]:
        if receipt.get(key) != coverage[role]["ids_sha256"]:
            raise ValueError(f"CLIP refit and T5 cohorts disagree on {key}")
    return coverage


def verify_inputs(root, split, receipt_path, encoder):
    receipt = json.loads(receipt_path.read_text())
    paths = {"split_sha256": split, "encoder_sha256": encoder, "metadata_sha256": root / "meta/smapshot.parquet",
             "feature_ids_sha256": root / "features/clip_vitl14_ids.npy",
             "features_sha256": root / "features/clip_vitl14.npy"}
    checked = {key: _sha256(path) for key, path in paths.items()}
    for key, digest in checked.items():
        if receipt.get(key) != digest:
            raise ValueError(f"{key} does not match the refitted CLIP receipt")
    if checked["split_sha256"] != json.loads((RELEASE / "summary.json").read_text())["manifest_sha256"]:
        raise ValueError("Training requires the released photo_random_v1 split")
    # Recorded legacy Gao deposits (data/gao_v2b/SHA256SUMS).
    if (checked["encoder_sha256"] == "90db6ba336e58a1ff3ad67ead0a5c3c0c8ee31c2fd641fb303f0da8c29bde3e6"
            or checked["features_sha256"] == "a8b7d78ab386ec95ddb2e94c97063ca8250f4017f694be6645b27e9f48bb9ca5"):
        raise ValueError("Legacy Gao weights/features were fitted before this split")
    coverage = check_cohorts(pd.read_csv(split), np.load(paths["feature_ids_sha256"], allow_pickle=False), receipt)
    checked.update(receipt_sha256=_sha256(receipt_path), grid_sha256=_sha256(root / "geo/grid_1km.npy"))
    return checked, coverage


def write_json(path, values):
    path.write_text(json.dumps(values, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def fit_towers(root, split, output, device, inputs):
    checkpoints = {}
    for name, filename in CONFIGS.items():
        config_path = CONFIG_DIR / filename
        cfg = yaml.safe_load(config_path.read_text())
        cfg.update(run_name=name, validation_metric=METRIC)
        target = output / name
        rel = Path("ckpt") / f"{name}.pt"
        signature = {**inputs, "training_config_sha256": _sha256(config_path), "device": device, "metric": METRIC}
        if target.exists():
            saved = json.loads((target / "provenance.json").read_text())
            if saved["inputs"] != signature or saved["checkpoint_sha256"] != _sha256(target / rel):
                raise ValueError(f"{name} checkpoint or provenance changed")
        else:
            with TemporaryDirectory(dir=output) as tmp:
                stage = Path(tmp) / name
                run_training(cfg, data_root=root, split_csv=split, output_root=stage, device=device,
                             validation_distance=checkpoint_distance)
                write_json(stage / "provenance.json", {"inputs": signature, "checkpoint_sha256": _sha256(stage / rel)})
                stage.rename(target)
        checkpoints[name] = target / rel
        print(f"Ready {name}: {target / rel}", flush=True)
    return checkpoints


@torch.inference_mode()
def fit_reranker(data, t0, t1, stage, device):
    references = data.table.loc[data.table.split.eq("train")]
    originals, groups = parent_reference_layout(references)
    parents = references.iloc[originals]
    gps = parents[GPS].to_numpy(dtype=np.float64, copy=True)
    vectors = encode_images(t0, data.features, references.feat_idx.to_numpy(), 2048)
    parent_ids = parents.id.to_numpy()
    years, _ = dates_to_retrieval_years(parents.date_shot_min, parents.date_shot_max)
    location_bases = _encode_gallery(t1, gps, device)

    def shortlist(rows):
        features = rows.feat_idx.to_numpy()
        query_vectors = encode_images(t0, data.features, features, 2048)
        candidates, visual = exact_parent_cosine_topk(query_vectors, vectors, groups, top_k=TOP_K, device=device)
        query_years, _ = dates_to_retrieval_years(rows.date_shot_min, rows.date_shot_max)
        location = _score(t1, data, features, location_bases, candidates, device)
        return candidates, visual, query_years, location

    val = data.table.loc[data.table.split.eq("val")]
    candidates, visual, query_years, location = shortlist(val)
    val_indices = np.arange(len(val))

    def select(param, grid, choose):
        curve = []
        for value in grid:
            winners = candidates[val_indices, choose(value)]
            errors = lv95_km(val[GPS], gps[winners])
            curve.append({param: value, "median_km": float(np.median(errors)), "mean_km": float(errors.mean())})
        best = min(curve, key=lambda row: (row["median_km"], row[param]))
        return best[param], curve

    def date_scores(gamma):
        return year_scores(visual, query_years, years[candidates], gamma)

    gamma, gamma_curve = select("gamma", DEFAULT_GAMMAS, lambda g: np.argmax(date_scores(g), axis=1))
    base = date_scores(gamma)
    weight, weight_curve = select("weight", WEIGHTS, lambda w: choose_candidates(base, location, w))
    selection = {"gamma": gamma, "weight": weight, "gamma_curve": gamma_curve, "weight_curve": weight_curve,
                 "validation_n": len(val), "validation_ids_sha256": _ids_hash(np.sort(val.id)),
                 "gallery_ids_sha256": _ids_hash(parent_ids), "gallery_parents": len(parents),
                 "gallery_variants": len(references) - len(parents), "distance": METRIC}
    write_json(stage / "validation_selection.json", selection)
    np.savez(stage / "t5_gallery.npz", vectors=vectors, gps=gps, groups=groups, ids=parent_ids, years=years)

    test = data.table.loc[data.table.split.eq("test_in")]
    candidates, visual, query_years, location = shortlist(test)
    base = year_scores(visual, query_years, years[candidates], gamma)
    rank = choose_candidates(base, location, weight)
    selected = candidates[np.arange(len(test)), rank]
    predictions = test[["id", "split", "block", *GPS]].copy()
    predictions["lat_pred"], predictions["lon_pred"] = gps[selected].T
    predictions["neighbor_id"] = parent_ids[selected]
    predictions["visual_rank"] = rank + 1
    predictions["error_km"] = lv95_km(test[GPS], gps[selected])
    return predictions, selection


def run(data_root, split_csv, feature_receipt, encoder_checkpoint, output_dir, device="cuda"):
    feature_receipt = feature_receipt or data_root / "features/refit_receipt.json"
    inputs, coverage = verify_inputs(data_root, split_csv, feature_receipt, encoder_checkpoint)
    output_dir.mkdir(parents=True, exist_ok=True)
    destination = output_dir / "T5"
    if destination.exists():
        raise FileExistsError(f"Completed T5 output already exists: {destination}")
    torch.set_num_threads(4)
    if torch.device(device).type == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = False
    checkpoints = fit_towers(data_root, split_csv, output_dir, device, inputs)
    t0, p0 = load_temporal_checkpoint(checkpoints["T0"])
    t1, p1 = load_temporal_checkpoint(checkpoints["T1"], device=device)
    data = load_temporal_data(data_root, split_csv, time_config=p1["time_config"])
    with TemporaryDirectory(dir=output_dir) as tmp:
        stage = Path(tmp) / "T5"
        stage.mkdir()
        predictions, selection = fit_reranker(data, t0, t1, stage, device)
        if _ids_hash(np.sort(predictions.id)) != coverage["test_in"]["ids_sha256"]:
            raise ValueError("Test predictions do not cover the verified official test cohort")
        torch.save({"model": "T5", "format_version": 1, "top_k": TOP_K, "parent_grouping": True,
                    **{key: selection[key] for key in ("gamma", "weight", "gallery_ids_sha256")},
                    "t0_source_sha256": _sha256(checkpoints["T0"]), "t1_source_sha256": _sha256(checkpoints["T1"]),
                    "encoder_sha256": inputs["encoder_sha256"], "t0": _restore_section(p0), "t1": _restore_section(p1),
                    "input_sha256": {"metadata": inputs["metadata_sha256"], "split": inputs["split_sha256"],
                                     "features": inputs["features_sha256"], "feature_ids": inputs["feature_ids_sha256"]}},
                   stage / "T5.pt")
        predictions.to_parquet(stage / "test_predictions.parquet", index=False)
        output_hashes = {file.name: _sha256(file) for file in stage.iterdir()}
        write_json(stage / "summary.json", {"inputs": inputs, "coverage": coverage, "distance": METRIC,
                   "test": {"n": len(predictions), "median_km": float(predictions.error_km.median()),
                            "mean_km": float(predictions.error_km.mean())},
                   "selection_split": "val", "evaluation_split": "test_in", "artifacts_sha256": output_hashes})
        stage.rename(destination)
    return destination / "summary.json"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", required=True, type=Path)
    parser.add_argument("--split-csv", type=Path, default=RELEASE / "main.csv.gz")
    parser.add_argument("--feature-receipt", type=Path, help="Default: DATA_ROOT/features/refit_receipt.json")
    parser.add_argument("--encoder-checkpoint", required=True, type=Path)
    parser.add_argument("--output-dir", required=True, type=Path)
    parser.add_argument("--device", choices=["cpu", "cuda"], default="cuda")
    print(run(**vars(parser.parse_args())), flush=True)


if __name__ == "__main__":
    main()
