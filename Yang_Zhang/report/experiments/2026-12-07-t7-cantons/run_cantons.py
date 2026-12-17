"""Fit T7 with leave-canton-out expert errors; evaluate the fixed Ticino expert pair."""
import argparse
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import sys
from tempfile import TemporaryDirectory

import joblib
import numpy as np
import pandas as pd

BASELINE = Path("D:/CS433-T1/2026-12-07-t7-gao-v2b")
OUTPUT = Path("D:/CS433-T1/2026-12-07-t7-cantons")
BASELINE_SUMMARY = "23eecf9cec413264e902794a655954d2ee93faf6696d302e980eee358a3c64ed"
DATA_RECEIPT = "d561298e2f08aed93d71b45d0ca3d566b7e2d6e4fa291468f0f09d4e89066a10"
BORDER = "d2260ef267949d6816b8dee35d780b97cf85636af7caef4af2fc8a164637928f"
CANONICAL = "67d2a56bcad5ba826d73a63174315779827456fd9011e40583f743021e72a0a3"
TEST_COUNTS = {"test_region": 13039, "test_city": 3377, "test_in": 47593}
ERRORS = ["T4_error_km", "T5_error_km"]
BUDGET = 59196
SEED = 42


def sha(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(4 * 1024**2), b""):
            h.update(block)
    return h.hexdigest()


def require_hash(path, expected):
    if sha(path) != expected:
        raise ValueError(f"Unrecognised input fingerprint: {path}")


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def status(root, stage, **details):
    record = {"stage": stage, "updated": datetime.now(timezone.utc).isoformat(), **details}
    temp = root / "status.json.new"
    temp.write_text(json.dumps(record, indent=2) + "\n", encoding="utf-8")
    os.replace(temp, root / "status.json")
    print(stage, details, flush=True)


def present(rows, ids):
    """Select original photos by ID in stable order, rejecting repeats or missing IDs."""
    return rows.set_index("id", verify_integrity=True).loc[np.sort(ids)].reset_index()


def official_rows(baseline, canonical):
    from models.t6_router.regional_closer import distance_metrics

    folder = baseline / "folds/results"
    require_hash(folder / "summary.json", BASELINE_SUMMARY)
    saved = read(folder / "summary.json")
    require_hash(folder / "decisions.parquet", saved["files"]["decisions.parquet"])
    frame = pd.read_parquet(folder / "decisions.parquet")
    frame = frame.loc[frame.official_split.isin(TEST_COUNTS)].sort_values("id").reset_index(drop=True)
    if frame.id.duplicated().any() or frame.official_split.value_counts().to_dict() != TEST_COUNTS:
        raise ValueError("Archived official evaluation photos differ from the locked evaluation cohort")
    original = pd.read_csv(canonical, usecols=["id", "block", "split"]).set_index("id", verify_integrity=True)
    assigned = original.loc[frame.id]
    np.testing.assert_array_equal(frame.official_split, assigned.split)
    np.testing.assert_array_equal(frame.block, assigned.block)
    np.testing.assert_array_equal(frame.T7_choose_T4, frame.T4_expected_km < frame.T5_expected_km)
    for split, cohort in frame.groupby("official_split"):
        actual = distance_metrics(cohort, cohort.T7_choose_T4)
        for metric in ("accuracy_non_ties_pct", "median_km", "mean_km", "mean_oracle_regret_km", "hit_25km_pct"):
            np.testing.assert_allclose(actual[metric], saved["metrics"][split]["T7_Gao"][metric], rtol=1e-10)
    return frame, saved


def paired_intervals(rows, candidate, previous, repetitions=2000):
    """Photo-weighted paired differences from resampling complete official spatial blocks."""
    from models.t6_router.regional_closer import _choices

    new, old = _choices(rows, candidate), _choices(rows, previous)
    e4, e5 = rows[ERRORS].to_numpy(dtype=float).T
    old_error, new_error = np.where(old, e4, e5), np.where(new, e4, e5)
    oracle = np.minimum(e4, e5)
    unequal = e4 != e5
    paired = pd.DataFrame({"block": rows.block.to_numpy(), "n": 1, "unequal": unequal,
                           "correct_gain": ((new_error == oracle) & unequal).astype(int)
                                         - ((old_error == oracle) & unequal).astype(int),
                           "km_saved": old_error - new_error})
    if paired.block.isna().any():
        raise ValueError("Cluster bootstrap requires a block for every query")
    totals = paired.groupby("block")[["n", "unequal", "correct_gain", "km_saved"]].sum().to_numpy()
    nblocks = len(totals)
    result = {"blocks": nblocks, "repetitions": repetitions, "seed": SEED}
    if nblocks < 2:
        return {**result, "accuracy_gain_pp_ci95": None, "mean_error_reduction_km_ci95": None}
    draws = np.random.default_rng(SEED).integers(nblocks, size=(repetitions, nblocks))
    n, non_ties, correct_gain, km_saved = totals[draws].sum(axis=1).T
    valid = non_ties > 0
    return {**result, "accuracy_gain_pp_ci95": np.quantile(100 * correct_gain[valid] / non_ties[valid],
             [.025, .975]).tolist() if valid.any() else None,
            "mean_error_reduction_km_ci95": np.quantile(km_saved / n, [.025, .975]).tolist()}


def evaluate_choices(rows, choices, comparisons, bootstrap=False):
    from models.t6_router.regional_closer import distance_metrics, paired_distances

    methods = {name: distance_metrics(rows, picks) for name, picks in choices.items()}
    methods["always_T4"] = distance_metrics(rows, np.ones(len(rows), dtype=bool))
    methods["always_T5"] = distance_metrics(rows, np.zeros(len(rows), dtype=bool))
    paired = {}
    for candidate, previous in comparisons:
        changes = paired_distances(rows, choices[candidate], choices[previous])
        new, old = methods[candidate], methods[previous]
        if changes["net_correct_non_ties"] != new["correct_non_ties"] - old["correct_non_ties"]:
            raise ValueError("Inconsistent net count of newly correct selections")
        changes["median_error_reduction_km"] = old["median_km"] - new["median_km"]
        if bootstrap:
            changes["paired_block_intervals"] = paired_intervals(rows, choices[candidate], choices[previous])
        paired[f"{candidate}_vs_{previous}"] = changes
    return {"methods": methods, "paired": paired}


def training_arms(development, baseline, archive):
    from models.t6_router.coverage_gate import _signature
    from models.t6_router.expanded_regions import SEVEN

    arms = {"canton_full": development}
    if len(development) > BUDGET:
        sample_ids = np.random.default_rng(SEED).choice(development.id, size=BUDGET, replace=False)
        arms["canton_budget"] = present(development, sample_ids)
    previous = []
    for region in SEVEN:
        path = baseline / "folds" / region / "experts/predictions.parquet"
        if not path.exists():
            return arms, {"available": False, "reason": "Previous regional prediction files are unavailable"}
        require_hash(path, archive["inputs"]["folds"][region]["expert_predictions_sha256"])
        previous.append(pd.read_parquet(path))
    previous = pd.concat(previous, ignore_index=True).sort_values("id").reset_index(drop=True)
    if len(previous) != BUDGET or previous.id.duplicated().any() or _signature(previous, ["id"]) != archive["training_ids_sha256"]:
        raise ValueError("Previous seven-region expert rows differ from the baseline T7 training photos")
    common = np.intersect1d(development.id, previous.id)
    if len(common) < 2:
        return arms, {"available": False, "reason": "Too few overlapping development photos"}
    arms["canton_shared"] = present(development, common)
    if len(common) < BUDGET:
        arms["window_shared"] = present(previous, common)
    return arms, {"available": True, "common_photos": len(common), "original_window_n": BUDGET,
                  "window_comparator": "window_shared" if len(common) < BUDGET else "previous_T7",
                  "interpretation": "Same selector training photo IDs and experts retrained under each holdout "
                                    "protocol; source expert training and validation geography can differ."}


def fit_study(root, baseline, canonical, manifest, splits):
    from models.t6_router.coverage_gate import _signature
    from models.t6_router.run_coverage_study import read_fold
    from models.t7_error_regression.model import INPUT_COLUMNS, REGRESSOR_PARAMS, fit, predict

    official, archive = official_rows(baseline, canonical)
    folds, receipts, reserved = [], {}, {}
    for slug, split in splits.items():
        rows, receipt = read_fold(root / "folds", slug, split)
        spec = manifest["regions"][slug]
        required = (receipt["query_count"] == spec["query"], receipt["rerank_validation_count"] == spec["val"],
                    receipt["unique_train_parents"] == spec["train_real"],
                    receipt["train_count"] == spec["train_real"] + spec["train_variant"])
        if not all(required):
            raise ValueError(f"Fold {slug} evidence differs from split counts")
        receipts[slug] = {key: receipt[key] for key in ("query_count", "query_ids_sha256", "train_count",
                          "rerank_validation_count", "predictions_sha256", "gamma", "weight", "inputs")}
        if spec["role"] == "reserved":
            reserved[slug] = rows
        elif spec["role"] == "development":
            folds.append(rows)
        else:
            raise ValueError(f"Unknown fold role: {spec['role']}")
    development = pd.concat(folds, ignore_index=True).sort_values("id").reset_index(drop=True)
    ids = pd.concat([development.id, official.id, *[v.id for v in reserved.values()]], ignore_index=True)
    if (ids <= 0).any() or ids.duplicated().any():
        raise ValueError("Training, reserved cantons and official tests must contain disjoint positive photo IDs")
    canonical_roles = pd.read_csv(canonical, usecols=["id", "split"]).set_index("id").split
    if not canonical_roles.loc[development.id].isin(["train", "val"]).all():
        raise ValueError("Official test or buffer photo in selector training")
    inputs = {"baseline_summary": BASELINE_SUMMARY, "baseline_decisions": archive["files"]["decisions.parquet"],
              "dataset_receipt": DATA_RECEIPT, "split_manifest": sha(root / "splits/manifest.json"),
              "fold_predictions": receipts, "regressor_parameters": REGRESSOR_PARAMS,
              "study_code": sha(Path(__file__))}
    destination = root / "results"
    if destination.exists():
        report = read(destination / "summary.json")
        if report["inputs"] != inputs:
            raise ValueError("Existing study results have different inputs")
        for name, digest in report["files"].items():
            require_hash(destination / name, digest)
        return report
    arms, shared_info = training_arms(development, baseline, archive)
    train_columns = [*INPUT_COLUMNS, *ERRORS]
    with TemporaryDirectory(dir=root) as temporary:
        stage = Path(temporary) / "results"
        stage.mkdir()
        model_audit = {}
        models = {}
        for name, rows in arms.items():
            print("Fitting", name, len(rows), flush=True)
            models[name] = fit(rows.loc[:, train_columns])
            joblib.dump(models[name], stage / f"{name}.joblib", compress=3)
            model_audit[name] = {"n": len(rows), "training_ids_sha256": _signature(rows, ["id"]),
                                 "sample_n_by_region": rows.region.value_counts().sort_index().to_dict()}
        groups = {split: official.loc[official.official_split.eq(split)].reset_index(drop=True) for split in TEST_COUNTS}
        groups.update({f"reserved_{slug}": rows for slug, rows in reserved.items()})
        metrics, frames = {}, []
        for cohort, rows in groups.items():
            is_official = cohort in TEST_COUNTS
            choices, comparisons = {}, []
            out = rows[["id", "block", "latitude", "longitude", "T4_lat_pred", "T4_lon_pred", "T5_lat_pred",
                        "T5_lon_pred", *ERRORS]].copy()
            out["cohort"] = cohort
            if is_official:
                choices["previous_T7"] = rows.T7_choose_T4.to_numpy()
                out["previous_T7_choose_T4"] = choices["previous_T7"]
            for name, model in models.items():
                if not is_official and name == "window_shared":
                    continue
                predictions = predict(model, rows.loc[:, list(INPUT_COLUMNS)])
                choices[name] = predictions.T7_choose_T4.to_numpy()
                out[f"{name}_choose_T4"] = choices[name]
                out[f"{name}_T4_expected_km"] = predictions.T4_expected_km
                out[f"{name}_T5_expected_km"] = predictions.T5_expected_km
                if is_official and name in ("canton_full", "canton_budget"):
                    comparisons.append((name, "previous_T7"))
            if is_official and shared_info["available"]:
                comparisons.append(("canton_shared", shared_info["window_comparator"]))
            e4, e5 = rows[ERRORS].to_numpy().T
            out["canton_full_error_km"] = np.where(choices["canton_full"], e4, e5)
            for axis in ("lat", "lon"):
                out[f"canton_full_{axis}_pred"] = np.where(choices["canton_full"], rows[f"T4_{axis}_pred"], rows[f"T5_{axis}_pred"])
            metrics[cohort] = evaluate_choices(rows, choices, comparisons, bootstrap=cohort=="test_region")
            frames.append(out)
        decisions = pd.concat(frames, ignore_index=True)
        decisions.to_parquet(stage / "decisions.parquet", index=False)
        report = {"primary_test": "test_region", "primary_method": "canton_full", "matched_budget_seed": SEED,
                  "inputs": inputs, "training": model_audit, "shared_id_sensitivity": shared_info, "metrics": metrics,
                  "reserved_comparison": "The internal reserved canton is compared with always-T4 and always-T5 "
                      "using its own geographically withheld expert predictions. The historical T7 was not trained under that exclusion.",
                  "upstream_scope": "Gao CLIP stayed fixed. Internal canton exclusions apply to all downstream training. "
                      "Gao's original supervised training could include these development cantons; official Ticino was excluded.",
                  "evaluation_scope": "Ticino was previously inspected and is a predeclared repeat test. Bern city and regular "
                      "tests are secondary. Accuracy omits ties; reported km metrics include all photos."}
        report["files"] = {p.name: sha(p) for p in sorted(stage.iterdir())}
        (stage / "summary.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
        stage.rename(destination)
    return report


def run(args):
    root = args.output.resolve()
    root.mkdir(parents=True, exist_ok=True)
    baseline = args.baseline.resolve()
    repo = (args.repo or baseline / "worker").resolve()
    sys.path.insert(0, str(repo))
    os.environ["P2_DATA"] = str(root / "runtime")
    from canton_splits import write_canton_splits
    from models.t6_router.region_experts import run_experts

    workspace = args.workspace.resolve()
    canonical = (args.canonical or repo / "data/splits/main.csv.gz").resolve()
    country = (args.border or workspace / "data/local_runs/t6_aug8192/bundle_v2/ne_admin0.gpkg").resolve()
    data = baseline / "dataset"
    status(root, "checking")
    require_hash(canonical, CANONICAL)
    require_hash(country, BORDER)
    require_hash(data / "cache_receipt.json", DATA_RECEIPT)
    for name, checksum in read(data / "cache_receipt.json")["files"].items():
        require_hash(data / name, checksum)
    splits = write_canton_splits(canonical_split=canonical, augmented_ids=data / "features/clip_vitl14_ids.npy",
                                metadata=data / "meta/smapshot.parquet", cantons=args.cantons.resolve(),
                                output_dir=root / "splits", reserve_canton=args.reserve_canton)
    manifest = read(root / "splits/manifest.json")
    if args.stage == "splits":
        status(root, "splits_ready", folds=len(splits))
        return
    if args.stage != "evaluate":
        work = [args.fold] if args.fold else sorted(splits)
        for number, slug in enumerate(work, start=1):
            if slug not in splits:
                raise ValueError(f"Unregistered canton fold {slug}")
            status(root, "experts", fold=slug, step=number, total=len(work))
            run_experts(workspace, data, splits[slug], root/"folds"/slug, device=args.device, refit_rerank=True, border_path=country)
    if args.stage != "experts":
        status(root, "selector")
        fit_study(root, baseline, canonical, manifest, splits)
        status(root, "completed", results=str(root / "results"))
    else:
        status(root, "experts_ready", n=len(work))


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workspace", type=Path, required=True)
    parser.add_argument("--cantons", type=Path, required=True)
    parser.add_argument("--baseline", type=Path, default=BASELINE)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    for name in ("repo", "canonical", "border"):
        parser.add_argument("--"+name, type=Path)
    parser.add_argument("--reserve-canton")
    parser.add_argument("--stage", choices=("all", "splits", "experts", "evaluate"), default="all")
    parser.add_argument("--fold", help="Single preparatory expert fold (stage=experts)")
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()
    if args.fold and args.stage != "experts":
        parser.error("--fold requires --stage experts")
    return args


if __name__ == "__main__":
    args = parse_args()
    try:
        run(args)
    except Exception as error:
        if args.output.is_dir():
            status(args.output, "failed", message=repr(error))
        raise
