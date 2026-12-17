"""Fit the archived 59,196-photo T7 protocol using Gao CLIP throughout both experts."""
import argparse
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd

from gao_inputs import DATASET_FILES, ENCODER, REAL_FEATURES, REAL_IDS, require_digest, sha

OFFICIAL = {"test_in": 47593, "test_city": 3377, "test_region": 13039}
CANONICAL = "67d2a56bcad5ba826d73a63174315779827456fd9011e40583f743021e72a0a3"
BORDER = "d2260ef267949d6816b8dee35d780b97cf85636af7caef4af2fc8a164637928f"
DEFAULT_REPO = Path(__file__).resolve().parents[3]


def official_roles(canonical, ids):
    from models.t6_router.region_splits import _parent_rows

    ids, parents = _parent_rows(canonical, ids)
    query = parents.split.isin(OFFICIAL)
    return pd.DataFrame({
        "id": ids, "block": parents.block, "region": np.where(query, "official", ""),
        "official_split": np.where(query, parents.split, ""),
        "split": np.select([parents.split.eq("train"), parents.split.eq("val"), query],
                           ["train","val","query"], default="ignore"),
    })


def official_csv(canonical, data, root):
    real = pd.read_csv(canonical, usecols=["id","split","block"])
    roles = official_roles(real, np.load(data / "features/clip_vitl14_ids.npy", allow_pickle=False))
    observed = roles.loc[roles.split.eq("query"), "official_split"].value_counts().to_dict()
    if observed != OFFICIAL or len(roles.loc[roles.split.eq("train")]) != 184500 or len(roles.loc[roles.split.eq("val")]) != 29529:
        raise ValueError(f"Unexpected official train/validation/test counts: {observed}")
    path = root / "official.csv.gz"
    with TemporaryDirectory(dir=root) as temp:
        expected = Path(temp) / path.name
        roles.to_csv(expected, index=False, compression={"method": "gzip", "mtime": 0})
        if path.exists():
            require_digest(path, sha(expected))
        else:
            expected.replace(path)
    return path


def validate_dataset(data):
    receipt = json.loads((data / "cache_receipt.json").read_text(encoding="utf-8"))
    inputs = receipt["inputs"]
    if (inputs["encoder"] != ENCODER or inputs["real_features"] != REAL_FEATURES or inputs["real_ids"] != REAL_IDS
            or inputs["source_dataset"] != DATASET_FILES or len(inputs["variant_sidecars"]) != 2
            or receipt["n_real"] != 269846 or receipt["n_variants"] != 8192):
        raise ValueError("Expected the verified Gao real and diffusion caches")
    for name, digest in receipt["files"].items():
        require_digest(data / name, digest)


def fit_and_evaluate(root, splits, data, baseline_path):
    import joblib
    from models.t6_router.coverage_gate import _signature, ERRORS
    from models.t6_router.expanded_regions import SEVEN, FINAL
    from models.t6_router.regional_closer import distance_metrics
    from models.t6_router.run_coverage_study import read_fold
    from models.t7_error_regression.model import INPUT_COLUMNS, REGRESSOR_PARAMS, fit, predict

    frames, provenance = {}, {}
    for name, split in splits.items():
        frames[name], receipt = read_fold(root, name, split)
        provenance[name] = {"query_n": len(frames[name]), "expert_inputs": receipt["inputs"],
                            "expert_predictions_sha256": receipt["predictions_sha256"],
                            "training_n": receipt["train_count"], "training_parents": receipt["unique_train_parents"],
                            "gamma": receipt["gamma"], "weight": receipt["weight"]}
    train = pd.concat([frames[name] for name in SEVEN], ignore_index=True).sort_values("id").reset_index(drop=True)
    reserved = frames[FINAL]
    official = frames["official"].merge(pd.read_csv(splits["official"], usecols=["id","official_split"]),
                                        on="id", how="left", validate="one_to_one")
    baseline = json.loads(baseline_path.read_text(encoding="utf-8"))
    training_ids = _signature(train, ["id"])
    if (training_ids != baseline["inputs"]["training_samples"]["full"]["ids_sha256"]
            or len(train) != 59196 or len(reserved) != 4664 or len(official) != sum(OFFICIAL.values())
            or pd.concat([train.id, reserved.id, official.id]).duplicated().any()):
        raise ValueError("Development, reserved or official IDs differ from the archived protocol")
    outputs = root / "results"
    signature = {"dataset_receipt_sha256": sha(data / "cache_receipt.json"), "archived_summary_sha256": sha(baseline_path),
                 "folds": provenance, "regressor_parameters": REGRESSOR_PARAMS}
    if outputs.exists():
        report = json.loads((outputs / "summary.json").read_text(encoding="utf-8"))
        if report["inputs"] != signature:
            raise ValueError("Existing T7 results differ from these inputs")
        for name, digest in report["files"].items():
            require_digest(outputs / name, digest)
        return report

    model = fit(train.loc[:, [*INPUT_COLUMNS, *ERRORS]])
    combined = pd.concat([reserved.assign(official_split=FINAL), official], ignore_index=True)
    decisions = predict(model, combined.loc[:, list(INPUT_COLUMNS)])
    combined = pd.concat([combined, decisions], axis=1)
    use_t4 = combined.T7_choose_T4.to_numpy()
    for name in ("lat_pred", "lon_pred", "error_km"):
        combined["T7_"+name] = np.where(use_t4, combined["T4_"+name], combined["T5_"+name])
    scores = {}
    for name in (FINAL, *OFFICIAL, "pooled"):
        keep = combined.official_split.ne(FINAL) if name == "pooled" else combined.official_split.eq(name)
        frame = combined.loc[keep]
        result = distance_metrics(frame, frame.T7_choose_T4)
        if name == FINAL:
            archived = baseline["new_final"]["full"]
        elif name == "pooled":
            archived = baseline["official"]["pooled"]["full"]
        else:
            archived = baseline["official"]["splits"][name]["full"]
        if archived["n"] != len(frame):
            raise ValueError(f"{name} evaluation size differs from the reference")
        scores[name] = {"T7_Gao": result, "T7_archived": archived,
                        "T4_Gao": distance_metrics(frame,np.ones(len(frame),dtype=bool)),
                        "T5_Gao": distance_metrics(frame,np.zeros(len(frame),dtype=bool)),
                        "median_delta_km": result["median_km"] - archived["median_km"]}
    report = {
        "training_n": len(train), "training_ids_sha256": training_ids, "inputs": signature, "metrics": scores,
        "development_encoder_scope": "Regional holdouts apply to downstream experts. Gao CLIP was frozen after "
                                     "upstream fitting on the original official training split; that split includes "
                                     "some internal regional photos. Official test photos are outside that split.",
        "pooling": "Each official test photo counts once; the internal reserved region is reported separately.",
    }
    with TemporaryDirectory(dir=root) as temp:
        stage = Path(temp) / "results"
        stage.mkdir()
        joblib.dump(model, stage / "T7_full.joblib")
        combined.to_parquet(stage / "decisions.parquet", index=False)
        report["files"] = {name: sha(stage/name) for name in ("T7_full.joblib", "decisions.parquet")}
        (stage/"summary.json").write_text(json.dumps(report, indent=2, allow_nan=False)+"\n", encoding="utf-8")
        stage.rename(outputs)
    print("COMPLETE", outputs/"summary.json", flush=True)
    return report


def run(args):
    sys.path.insert(0, str(args.repo.resolve()))
    from models.t6_router.expanded_regions import SEVEN, FINAL
    from models.t6_router.region_experts import run_experts
    from models.t6_router.run_coverage_study import _splits

    require_digest(args.canonical, CANONICAL)
    validate_dataset(args.data_root)
    border = args.border or args.workspace / "data/local_runs/t6_aug8192/bundle_v2/ne_admin0.gpkg"
    require_digest(border, BORDER)
    root = args.output
    root.mkdir(parents=True, exist_ok=True)
    splits = _splits(root, args.canonical, args.data_root / "features/clip_vitl14_ids.npy")
    splits["official"] = official_csv(args.canonical, args.data_root, root)
    names = args.folds or (*SEVEN, FINAL, "official")
    if args.stage != "summary":
        for name in names:
            print("Starting Gao expert fold", name, flush=True)
            kwargs = {"device": args.device, "refit_rerank": True}
            if args.border is not None:
                kwargs["border_path"] = args.border
            run_experts(args.workspace, args.data_root, splits[name], root / name, **kwargs)
    if args.stage != "experts":
        baseline = args.repo / "report/experiments/2026-11-22-local-models/t7/full_official.json"
        return fit_and_evaluate(root, splits, args.data_root, baseline)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo", default=DEFAULT_REPO, type=Path)
    for name in ("workspace","data-root","canonical","output"):
        parser.add_argument("--"+name, required=True, type=Path)
    parser.add_argument("--border", type=Path)
    parser.add_argument("--folds", nargs="+", choices=["dev"+str(i) for i in range(1,8)]+["new_final","official"])
    parser.add_argument("--stage", choices=["all","experts","summary"], default="all")
    parser.add_argument("--device", default="cuda")
    run(parser.parse_args())
