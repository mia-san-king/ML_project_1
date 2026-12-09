"""Rebuild the seven-window T7 with the same permanent canton exclusion as the new T7."""
import argparse
import os
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import json

import joblib
import numpy as np
import pandas as pd

from run_cantons import BASELINE, BASELINE_SUMMARY, BORDER, DATA_RECEIPT, ERRORS, OUTPUT
from run_cantons import evaluate_choices, present, read, require_hash, sha, status


def embargo_window(old, permanent, name):
    """Constrain every old train, calibrate and query photo to the permanent development side."""
    if old.id.duplicated().any() or permanent.id.duplicated().any():
        raise ValueError("Repeated photo in input fold")
    np.testing.assert_array_equal(old.id, permanent.id)
    np.testing.assert_array_equal(old.block, permanent.block)
    valid = {"query", "train", "val", "ignore"}
    if not set(old.split).issubset(valid) or not set(permanent.split).issubset(valid):
        raise ValueError("Unknown fold role")
    train = old.split.eq("train") & permanent.split.eq("train")
    val = old.split.eq("val") & permanent.split.eq("val")
    query = old.split.eq("query") & permanent.split.isin(["train", "val"])
    if not (old.loc[query, "region"] == name).all() or (old.loc[query|val,"id"] <= 0).any():
        raise ValueError(f"{name} has ambiguous labels or a synthetic evaluation image")
    rows = old[["id", "block"]].copy()
    rows["split"] = np.select([train, val, query], ["train", "val", "query"], default="ignore")
    rows["region"] = np.where(query, name, "")
    if not (train.any() and val.any()):
        raise ValueError(f"{name} has no training or calibration photos after exclusion")
    parents = rows.loc[train, "id"]
    if not (-parents[parents < 0]).isin(parents[parents > 0]).all():
        raise ValueError("Training includes a diffusion image without its original")
    return rows[["id", "split", "block", "region"]]


def write_windows(root, main, baseline, reserved, archive, regions):
    folder = root / "splits"
    permanent_path = main / "splits" / reserved["file"]
    require_hash(permanent_path, reserved["split_sha256"])
    permanent = pd.read_csv(permanent_path)
    baseline_folds = baseline / "folds/splits"
    source = {region: archive["inputs"]["folds"][region]["expert_inputs"]["split_sha256"] for region in regions}
    protocol = {"window_inputs":source, "permanent_split":reserved["split_sha256"], "driver":sha(Path(__file__)),
                "canton":reserved["name"]}
    if folder.exists():
        saved = read(folder / "manifest.json")
        if saved["inputs"] != protocol:
            raise ValueError("Existing embargoed windows have different source inputs")
        for info in saved["folds"].values():
            require_hash(folder/info["file"], info["split_sha256"])
        return saved
    with TemporaryDirectory(dir=root) as temp:
        stage = Path(temp)/"splits"
        stage.mkdir()
        folds, skipped = {}, []
        for name in regions:
            previous = baseline_folds / f"{name}.csv.gz"
            require_hash(previous, source[name])
            before = pd.read_csv(previous)
            rows = embargo_window(before, permanent, name)
            query_n = int(rows.split.eq("query").sum())
            if not query_n:
                skipped.append({"region":name,"original_queries":int(before.split.eq("query").sum()),"remaining_queries":0})
                continue
            file = stage / f"{name}.csv.gz"
            rows.to_csv(file, index=False, lineterminator="\n", compression={"method":"gzip","mtime":0})
            eligible = rows.id[rows.split.eq("train")]
            folds[name] = {"file":file.name,"split_sha256":sha(file),"n_query":query_n,
                           "n_train":len(eligible),"n_train_original":int((eligible>0).sum()),
                           "n_val":int(rows.split.eq("val").sum()),"original_queries":int(before.split.eq("query").sum())}
        if not folds:
            raise ValueError("The permanent exclusion eliminated every historical window")
        info = {"inputs":protocol,"folds":folds,"skipped":skipped}
        (stage/"manifest.json").write_text(json.dumps(info, indent=2)+"\n",encoding="utf-8")
        stage.rename(folder)
    return info


def evaluate(root, main, manifest, reserve, region_slug, canton_manifest, main_report):
    from models.t6_router.run_coverage_study import read_fold
    from models.t6_router.coverage_gate import _signature
    from models.t7_error_regression.model import fit, predict, INPUT_COLUMNS, REGRESSOR_PARAMS

    frames = []
    receipts = {}
    for key, spec in manifest["folds"].items():
        frame, receipt = read_fold(root/"folds",key,root/"splits"/spec["file"])
        if not (receipt["train_count"]==spec["n_train"] and receipt["query_count"]==spec["n_query"]
                    and receipt["rerank_validation_count"]==spec["n_val"] and receipt["unique_train_parents"]==spec["n_train_original"]):
            raise ValueError(f"Window {key} counts differ from the embargoed split")
        frames.append(frame)
        receipts[key] = {k:receipt[k] for k in ("inputs","predictions_sha256","query_ids_sha256","gamma","weight")}
    old = pd.concat(frames,ignore_index=True).sort_values("id").reset_index(drop=True)
    new_frames = []
    for key, spec in canton_manifest["regions"].items():
        if spec["role"]=="development":
            frame, receipt = read_fold(main/"folds",key,main/"splits"/spec["file"])
            if receipt["predictions_sha256"] != main_report["inputs"]["fold_predictions"][key]["predictions_sha256"]:
                raise ValueError("A canton OOF input changed after the main run")
            new_frames.append(frame)
    new = pd.concat(new_frames,ignore_index=True).sort_values("id").reset_index(drop=True)
    test, test_receipt = read_fold(main/"folds",region_slug,main/"splits"/reserve["file"])
    if (test_receipt["predictions_sha256"] != main_report["inputs"]["fold_predictions"][region_slug]["predictions_sha256"]
            or old.id.duplicated().any() or new.id.duplicated().any() or test.id.isin(old.id).any() or test.id.isin(new.id).any()):
        raise ValueError("Reserved labels or expert inputs overlap or changed")
    shared = np.intersect1d(old.id,new.id)
    if len(shared)<2:
        raise ValueError("Too few common selector training photos")
    signature = {"main_summary_sha256":sha(main/"results/summary.json"),"window_manifest_sha256":sha(root/"splits/manifest.json"),
                 "window_predictions":receipts,"reserved_expert_predictions":test_receipt["predictions_sha256"],
                 "model":REGRESSOR_PARAMS,"driver":sha(Path(__file__))}
    result = root/"results"
    if result.exists():
        report = read(result/"summary.json")
        if report["inputs"] != signature:
            raise ValueError("Existing reserved evaluation differs from the current inputs")
        for name, checksum in report["files"].items():
            require_hash(result/name,checksum)
        return report

    main_choices = pd.read_parquet(main/"results/decisions.parquet")
    original = main_choices.loc[main_choices.cohort.eq("reserved_"+region_slug)].set_index("id",verify_integrity=True)
    original = original.loc[test.id]
    for col in [*ERRORS, "T4_lat_pred","T4_lon_pred","T5_lat_pred","T5_lon_pred","block"]:
        np.testing.assert_array_equal(test[col],original[col])
    pred_columns = list(INPUT_COLUMNS)
    fit_columns = [*pred_columns,*ERRORS]
    with TemporaryDirectory(dir=root) as temp:
        stage = Path(temp)/"results"
        stage.mkdir()
        out = test[["id","block","latitude","longitude","T4_lat_pred","T4_lon_pred","T5_lat_pred","T5_lon_pred",*ERRORS]].copy()
        out["canton_full_choose_T4"] = original.canton_full_choose_T4.to_numpy(dtype=bool)
        out["canton_full_T4_expected_km"] = original.canton_full_T4_expected_km.to_numpy()
        out["canton_full_T5_expected_km"] = original.canton_full_T5_expected_km.to_numpy()
        choices = {"canton_full":out.canton_full_choose_T4.to_numpy()}
        train = {"windows_full": old, "canton_shared": present(new,shared)}
        if len(old)!=len(shared):
            train["windows_shared"] = present(old,shared)
        control = "windows_shared" if "windows_shared" in train else "windows_full"
        audit = {"canton_full":main_report["training"]["canton_full"]}
        for name, rows in train.items():
            print("Fitting reserve control",name,len(rows),flush=True)
            model = fit(rows.loc[:, fit_columns])
            preds = predict(model,test.loc[:, pred_columns])
            choices[name] = preds.T7_choose_T4.to_numpy()
            for col in ("T4_expected_km","T5_expected_km"):
                out[f"{name}_{col}"] = preds[col]
            out[f"{name}_choose_T4"] = choices[name]
            joblib.dump(model,stage/f"{name}.joblib",compress=3)
            audit[name] = {"n":len(rows),"training_ids_sha256":_signature(rows,["id"]),
                           "sample_n_by_region":rows.region.value_counts().sort_index().to_dict()}
        metrics = evaluate_choices(test,choices,[("canton_full","windows_full"),("canton_shared",control)],bootstrap=True)
        primary = main_report["metrics"]["reserved_"+region_slug]["methods"]["canton_full"]
        if metrics["methods"]["canton_full"] != primary:
            raise ValueError("Canton full results changed during independent evaluation")
        out.to_parquet(stage/"decisions.parquet",index=False)
        report = {"canton":reserve["name"],"inputs":signature,"training":audit,"metrics":metrics,"shared_training_ids_n":len(shared),
                  "nontuned_test_scope":"The province and a 10 km buffer were excluded from all downstream expert fits, "
                  "checkpoint/rerank calibration, and router training in both strategies. The fixed Gao encoder could "
                  "have seen this canton while fine-tuning on the original official training set. Both methods see "
                  "identical reserved T4/T5 outputs and confidences. This is one reserved canton.",
                  "training_control":"Full arms use their own complete OOF cohorts. The matched arms use the same "
                  "photo IDs with separately produced expert error labels. Positive paired improvements favor canton training."}
        report["files"] = {p.name:sha(p) for p in sorted(stage.iterdir())}
        (stage/"summary.json").write_text(json.dumps(report,indent=2,allow_nan=False)+"\n",encoding="utf-8")
        stage.rename(result)
    return report


def run(args):
    baseline = args.baseline.resolve()
    main = args.main.resolve()
    root = main/"reserved_comparison"
    root.mkdir(parents=True,exist_ok=True)
    sys.path.insert(0,str((args.repo or baseline/"worker").resolve()))
    os.environ["P2_DATA"] = str(root/"runtime")
    from models.t6_router.expanded_regions import SEVEN
    from models.t6_router.region_experts import run_experts

    status(root,"checking")
    require_hash(baseline/"folds/results/summary.json",BASELINE_SUMMARY)
    require_hash(baseline/"dataset/cache_receipt.json",DATA_RECEIPT)
    for name,digest in read(baseline/"dataset/cache_receipt.json")["files"].items():
        require_hash(baseline/"dataset"/name,digest)
    archive = read(baseline/"folds/results/summary.json")
    main_report = read(main/"results/summary.json")
    if main_report["inputs"]["baseline_summary"]!=BASELINE_SUMMARY or main_report["inputs"]["dataset_receipt"]!=DATA_RECEIPT:
        raise ValueError("Unexpected accepted primary experiment")
    require_hash(main/"splits/manifest.json",main_report["inputs"]["split_manifest"])
    require_hash(main/"results/decisions.parquet",main_report["files"]["decisions.parquet"])
    canton_manifest = read(main/"splits/manifest.json")
    reserved = {slug:spec for slug,spec in canton_manifest["regions"].items() if spec["role"]=="reserved"}
    if len(reserved)!=1 or canton_manifest["reserve_canton"]!="Graubünden":
        raise ValueError("Expected the preregistered Graubünden exclusion")
    region_slug, reserve = next(iter(reserved.items()))
    workspace = args.workspace.resolve()
    border = args.border or workspace/"data/local_runs/t6_aug8192/bundle_v2/ne_admin0.gpkg"
    require_hash(border,BORDER)
    manifest = write_windows(root,main,baseline,reserve,archive,SEVEN)
    if args.stage=="splits":
        status(root,"splits_ready",folds=len(manifest["folds"]))
        return
    if args.stage!="evaluate":
        names = [args.fold] if args.fold else list(manifest["folds"])
        for step,slug in enumerate(names,1):
            spec = manifest["folds"][slug]
            status(root,"window_experts",fold=slug,step=step,total=len(names))
            run_experts(workspace,baseline/"dataset",root/"splits"/spec["file"],root/"folds"/slug,
                        device=args.device,refit_rerank=True,border_path=border)
    if args.stage!="experts":
        status(root,"evaluating")
        evaluate(root,main,manifest,reserve,region_slug,canton_manifest,main_report)
        status(root,"completed",results=str(root/"results"))
    else:
        status(root,"experts_ready",n=len(names))


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workspace",type=Path,required=True)
    parser.add_argument("--baseline",type=Path,default=BASELINE)
    parser.add_argument("--main",type=Path,default=OUTPUT)
    for name in ("repo","border"):
        parser.add_argument("--"+name,type=Path)
    parser.add_argument("--device",default="cuda")
    parser.add_argument("--stage",choices=["all","splits","experts","evaluate"],default="all")
    parser.add_argument("--fold")
    args=parser.parse_args()
    if args.fold and args.stage!="experts":
        parser.error("--fold requires --stage experts")
    try:
        run(args)
    except Exception as error:
        if (args.main/"reserved_comparison").is_dir():
            status(args.main/"reserved_comparison","failed",message=repr(error))
        raise
