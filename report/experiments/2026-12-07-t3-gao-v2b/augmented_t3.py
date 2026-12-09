"""Recover the augmented T3 from the official Gao T7 gallery and fixed validation gamma."""
import argparse
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd

COUNTS = {"val": 29529, "test_in": 47593, "test_city": 3377, "test_region": 13039}


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def run(repo, root, output, frozen):
    sys.path.insert(0, str(repo))
    sys.path.insert(0, str(repo / "report/experiments/2026-12-07-t7-gao-v2b"))
    import torch
    from run_gao_t7 import validate_dataset
    from gao_inputs import require_digest, sha
    from models.geoclip_time.lib.temporal_data import load_temporal_data
    from models.geoclip_time.lib.temporal_retrieval import rerank_by_date
    from models.geoclip_time.lib.temporal_training import load_temporal_checkpoint
    from models.geoclip_time.scripts.rerank_references import (
        _errors_km, _ids_hash, _metrics, build_prediction_rows, dates_to_retrieval_years, select_gamma_on_validation,
    )
    from models.t5_reranker.candidates import encode_images
    from models.t6_router.region_experts import _partition
    from scripts.augmentation.parent_retrieval import exact_parent_cosine_topk

    folds, dataset = root / "folds", root / "dataset"
    experts = folds / "official/experts"
    split = folds / "official.csv.gz"
    tower = folds / "official/towers/T0"
    weights = tower / "ckpt/T0.pt"
    gallery_path = experts / "t5_gallery.npz"
    cutoff_path = experts / "rerank_validation.json"
    receipt = read(experts / "summary.json")
    selection = read(cutoff_path)
    baseline = read(frozen)
    validate_dataset(dataset)
    require_digest(weights, receipt["inputs"]["T0"])
    require_digest(split, receipt["inputs"]["split_sha256"])
    require_digest(cutoff_path, receipt["rerank_validation_sha256"])
    inputs = read(tower / "provenance.json")["inputs"]
    if any(inputs[name] != digest for name, digest in read(dataset/"cache_receipt.json")["files"].items()
           if name != "splits/main.csv.gz"):
        raise ValueError("Official T0 and Gao dataset signatures differ")
    signature = {"checkpoint": sha(weights), "gallery": sha(gallery_path), "cutoff": sha(cutoff_path),
                 "split": sha(split), "baseline": sha(frozen), "cache_receipt": sha(dataset/"cache_receipt.json")}
    if output.exists():
        saved = read(output / "summary.json")
        if saved["inputs"] != signature:
            raise ValueError("Previously evaluated experiment has different input files")
        require_digest(output/"predictions.parquet", saved["predictions_sha256"])
        return saved

    torch.set_num_threads(4)
    torch.backends.cuda.matmul.allow_tf32 = False
    model, payload = load_temporal_checkpoint(weights)
    if payload["architecture"]["mode"] != "none" or receipt["top_k"] != 50:
        raise ValueError("Expected official T0 and 50 unique parent candidates")
    data = load_temporal_data(dataset, split, time_config=payload["time_config"])
    refs, parents, groups, query = _partition(data.table)
    val = data.table.loc[data.table.split.eq("val")].reset_index(drop=True)
    selected = pd.concat([val.id, query.id], ignore_index=True)
    if (_ids_hash(np.sort(selected)) != baseline["sorted_query_ids_le64_sha256"] or
            selected.duplicated().any() or selected.isin(parents.id).any() or
            len(refs) != 184500 or len(parents) != 176308 or
            _ids_hash(parents.id) != selection["gallery_ids_sha256"] or
            _ids_hash(val.id) != selection["ids_sha256"] or _ids_hash(query.id) != receipt["query_ids_sha256"]):
        raise ValueError("Official validation, tests, or training parent IDs differ")
    with np.load(gallery_path, allow_pickle=False) as g:
        np.testing.assert_array_equal(g["groups"], groups)
        np.testing.assert_array_equal(g["ids"], parents.id)
        gps, years, vectors = g["gps"], g["years"], g["vectors"]
    np.testing.assert_array_equal(gps, parents[["latitude", "longitude"]])
    np.testing.assert_array_equal(years, dates_to_retrieval_years(parents.date_shot_min, parents.date_shot_max)[0])
    if vectors.shape != (len(refs), model.embed_dim) or receipt["gamma"] != selection["gamma"]:
        raise ValueError("Unexpected T5 gallery dimensions or mismatched gamma")
    names = pd.read_csv(split, usecols=["id", "official_split"]).set_index("id", verify_integrity=True).official_split
    frames = []
    for role, rows in (("val", val), ("query", query)):
        images = encode_images(model, data.features, rows.feat_idx.to_numpy(), 2048)
        ids, visual = exact_parent_cosine_topk(images, vectors, groups, top_k=50, device="cuda")
        query_years, _ = dates_to_retrieval_years(rows.date_shot_min.to_numpy(), rows.date_shot_max.to_numpy())
        truth = rows[["latitude", "longitude"]].to_numpy()
        if role == "val":
            gamma, curve = select_gamma_on_validation(ids, visual, query_years, years, gps, truth, rows.split)
            np.testing.assert_allclose(pd.DataFrame(curve), pd.DataFrame(selection["gamma_curve"]), rtol=0, atol=1e-8)
            if gamma != receipt["gamma"]:
                raise ValueError("Replayed T3 validation optimum differs from recorded T5 gamma")
        for method, gamma in (("visual", 0.), ("year", receipt["gamma"])):
            winner = rerank_by_date(ids, visual, query_years, years, gps, gamma=gamma)
            frame = build_prediction_rows(rows, parents, winner, method=method, gamma=gamma)
            if role == "query":
                frame["split"] = frame.id.map(names)
            frame["error_km"] = _errors_km(truth, winner["pred_gps"])
            frames.append(frame)
        print(f"Recovered T3 for {len(rows)} {role} photos", flush=True)
    pred = pd.concat(frames, ignore_index=True)
    main = pred.loc[pred.method.eq("year")]
    if main.split.value_counts().to_dict() != COUNTS:
        raise ValueError("Unexpected official split sizes")
    by_split = {}
    for s in [*COUNTS, "pooled_tests"]:
        mask = main.split.ne("val") if s == "pooled_tests" else main.split.eq(s)
        new = _metrics(main.loc[mask, "error_km"].to_numpy())
        by_split[s] = {"gao": new}
        if s in COUNTS:
            old = baseline["splits"][s]["T3"]
            by_split[s].update(frozen=old, change_in_median_km=new["median_km"]-old["median_km"],
                               change_in_acc25_pp=new["acc@25km"]-old["acc@25km"])
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output.parent) as tmp:
        stage = Path(tmp) / "result"
        stage.mkdir()
        pred.to_parquet(stage / "predictions.parquet", index=False)
        summary = {"inputs": signature, "train_originals": len(parents), "train_variants": len(refs)-len(parents),
                   "top_k_parents": 50, "gamma": receipt["gamma"], "validation_curve_reproduced": True,
                   "device": torch.cuda.get_device_name(), "tf32": False, "splits": by_split,
                   "predictions_sha256": sha(stage/"predictions.parquet")}
        (stage/"summary.json").write_text(json.dumps(summary, indent=2, allow_nan=False)+"\n", encoding="utf-8")
        stage.rename(output)
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo", type=Path, required=True, help="Verified unpacked T7 source tree")
    parser.add_argument("--root", type=Path, required=True, help="Directory containing dataset/ and folds/")
    parser.add_argument("--output", type=Path, required=True, help="New T3 result directory")
    parser.add_argument("--frozen", type=Path, required=True, help="Archived November 22 T5 comparison.json with T3 controls")
    args = parser.parse_args()
    print(json.dumps(run(args.repo.resolve(), args.root.resolve(), args.output.resolve(), args.frozen.resolve())["splits"], indent=2))
