"""Compare T1 with Gao's supervised CLIP features to the original frozen T1."""
import hashlib
import json
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import yaml


RUN = Path(__file__).resolve().parent
BASE = RUN.parents[1]
PREVIOUS = BASE / "runs/2026-11-18-geoclip-time"
GAO = Path("/rcp-scratch/students/zhengyan/ml-project2/v6_assets/feature_caches/v2B_6dc10602ae1e0189ecc4")
DATA = RUN / "data"
EVAL_SPLITS = ("val", "test_in", "test_city", "test_region")
STATUS = RUN / "status.json"
START = time.monotonic()


def save_json(path, obj):
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(obj, indent=2, allow_nan=False) + "\n")
    temporary.replace(path)


def state(stage, **details):
    save_json(STATUS, {"stage": stage, "elapsed_seconds": time.monotonic() - START, **details})
    print(stage, flush=True)


def digest(path):
    h = hashlib.sha256()
    with path.open("rb") as opened:
        for block in iter(lambda: opened.read(8 * 2**20), b""):
            h.update(block)
    return h.hexdigest()


def main():
    state("input verification")
    manifest = json.loads((GAO / "manifest.json").read_text())
    parent_manifest = json.loads((PREVIOUS / "input_manifest.json").read_text())
    assert manifest["complete"] and manifest["dim"] == 768
    for item in parent_manifest["inputs"]:
        assert digest(Path(item["path"])) == item["sha256"], item["path"]
    for field in ("features", "ids"):
        assert digest(GAO / (field + ".npy")) == manifest[field + "_sha256"]
    assert subprocess.check_output(["git", "-C", str(BASE / "ML_project_1"), "rev-parse", "HEAD"], text=True).strip() == parent_manifest["code_commit"]
    sys.path.insert(0, str(RUN / "source"))
    from models.geoclip_time.lib.temporal_training import run_training, run_prediction, _distance_errors

    config = yaml.safe_load((PREVIOUS / "T1_dual_time_full.yaml").read_text())
    old_name = config["run_name"]
    old_log = json.loads((BASE / "data/results/metrics" / (old_name + "_train_log.json")).read_text())
    split_file = Path(config["split_csv"])
    splits = pd.read_csv(split_file).set_index("id", verify_integrity=True)
    original_ids = np.load(BASE / "data/features/clip_vitl14_ids.npy")
    gao_ids = np.load(GAO / "ids.npy")
    assert gao_ids.dtype.kind in "iu" and original_ids.dtype.kind in "iu"
    assert len(np.unique(original_ids)) == len(original_ids)
    lookup = pd.Index(gao_ids)
    assert lookup.is_unique
    original_splits = splits.loc[original_ids, "split"]
    keep = original_splits.isin(["train", *EVAL_SPLITS]).to_numpy()
    ordered_ids = original_ids[keep]
    take = lookup.get_indexer(ordered_ids)
    assert len(ordered_ids) == len(gao_ids) and np.all(take >= 0)
    np.testing.assert_array_equal(gao_ids[take], ordered_ids)
    subset_splits = original_splits.to_numpy()[keep]
    validation_positions = np.flatnonzero(subset_splits == "val")
    selected = np.sort(np.random.default_rng(config["seed"]).choice(validation_positions, config["val_limit"], replace=False))
    assert ordered_ids[selected].tolist() == old_log["validation_ids"]
    dest_features = DATA / "features"
    dest_features.mkdir(parents=True)
    for common in ("meta", "geo"):
        (DATA / common).symlink_to(BASE / "data" / common, target_is_directory=True)
    feat_name = "gao_v2b"
    np.save(dest_features / (feat_name + "_ids.npy"), ordered_ids)
    source_array = np.load(GAO / "features.npy", mmap_mode="r")
    assert source_array.dtype == np.float16 and source_array.shape == (len(gao_ids), 768)
    out = np.lib.format.open_memmap(dest_features / (feat_name + ".npy"), mode="w+", dtype=source_array.dtype, shape=source_array.shape)
    for start in range(0, len(ordered_ids), 4096):
        stop = min(start + 4096, len(ordered_ids))
        out[start:stop] = source_array[take[start:stop]]
    out.flush()
    del out
    config.update(run_name="T1_gao_v2b_s0", features=feat_name, data_root=str(DATA))
    (RUN / "config.yaml").write_text(yaml.safe_dump(config, sort_keys=False))
    audit = {
        "source_cache": manifest, "baseline_commit": parent_manifest["code_commit"], "frozen_baseline_run": old_name,
        "same_train_and_evaluation_ids": True, "same_ordered_256_validation_ids": True,
        "split_counts": {k:int(v) for k,v in pd.Series(subset_splits).value_counts().items()},
        "alignment": "Original T1 row order restricted to the five active splits; Gao features joined by photo ID.",
        "ordered_ids_npy_sha256": digest(dest_features / (feat_name + "_ids.npy")),
    }
    save_json(RUN / "audit.json", audit)
    state("training", **{"train_count": audit["split_counts"]["train"]})
    train_result = run_training(config, device="cuda")
    assert train_result["validation_ids"] == old_log["validation_ids"]
    checkpoint = train_result["checkpoint"]
    del train_result
    state("evaluation")
    result = run_prediction(checkpoint, device="cuda", splits=EVAL_SPLITS, allow_partial_features=True)
    full = pd.read_parquet(result["predictions"]).set_index(["id","split"], verify_integrity=True)
    frozen = pd.read_parquet(BASE / "data/results/preds" / (old_name + ".parquet")).set_index(["id","split"], verify_integrity=True)
    assert full.index.difference(frozen.index).empty and frozen.index.difference(full.index).empty
    full = full.loc[frozen.index]
    meta = pd.read_parquet(BASE / "data/meta/smapshot.parquet", columns=["id","latitude","longitude"]).set_index("id", verify_integrity=True)
    truth = meta.loc[full.index.get_level_values("id")]
    frozen_e = _distance_errors(truth, frozen[["lat_pred","lon_pred"]].to_numpy())
    gao_e = _distance_errors(truth, full[["lat_pred","lon_pred"]].to_numpy())
    totals = []
    for name in EVAL_SPLITS:
        mask = (full.index.get_level_values("split") == name)
        a, b = frozen_e[mask], gao_e[mask]
        assert np.isfinite(a).all() and np.isfinite(b).all() and len(a) == audit["split_counts"][name]
        totals.append({"split": name, "n": len(a), "frozen_median_km": float(np.median(a)), "gao_median_km": float(np.median(b)),
                       "median_delta_km": float(np.median(b) - np.median(a)),
                       "frozen_acc25_pct": float(100*np.mean(a <= 25)), "gao_acc25_pct": float(100*np.mean(b <= 25)),
                       "gao_closer_count": int(np.sum(b<a)), "frozen_closer_count":int(np.sum(a<b)), "equal_count":int(np.sum(a==b))})
    save_json(RUN / "paired_comparison.json", {"basis":"Paired photo IDs, Haversine distance; confidence intervals are not estimated.", "splits":totals})
    state("completed", rows=len(full))


if __name__ == "__main__":
    try:
        main()
    except Exception as e:
        state("failed", error=repr(e))
        raise
