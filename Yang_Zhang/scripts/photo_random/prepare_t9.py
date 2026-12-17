"""Replay a frozen photo-random T5 and export its inference-time error-head inputs."""
import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd
import torch

from models.geoclip_time.lib.temporal_data import load_temporal_data
from models.geoclip_time.scripts.rerank_references import _ids_hash, _sha256, dates_to_retrieval_years
from models.t5_reranker.candidates import encode_images, year_scores
from models.t5_reranker.predict_photo import _load_bundle
from models.t5_reranker.rerank import _encode_gallery, _score, choose_candidates, restore_tower
from models.t8_error.diagnostics import TOP_K, shortlist_diagnostics
from scripts.augmentation.parent_retrieval import exact_parent_cosine_topk


def winner_features(queries, source_groups, gallery, refs, visual, location, gamma, weight):
    """Only training-gallery coordinates, query dates and model scores enter the head."""
    ids, gps = gallery["ids"], gallery["gps"]
    years, _ = dates_to_retrieval_years(queries.date_shot_min, queries.date_shot_max)
    base = year_scores(visual, years, gallery["years"][refs], gamma)
    rank = choose_candidates(base, location, weight)
    row = np.arange(len(rank))
    winners = refs[row, rank]
    frame = queries[["id", "split", "block"]].reset_index(drop=True).copy()
    frame["source_group"] = source_groups.loc[frame.id].to_numpy()
    frame["T5_neighbor_id"] = ids[winners]
    frame["T5_lat_pred"], frame["T5_lon_pred"] = gps[winners].T
    frame["t5_visual_rank"] = rank + 1
    frame["t5_t3_score"] = base[row, rank]
    frame["t5_location_cosine"] = location[row, rank]
    diagnostics = shortlist_diagnostics(ids[refs], gps[refs], visual, ids[winners], rank + 1)
    return pd.concat([frame, diagnostics], axis=1)


def verify_test_winners(frame, original):
    """T9 reports the exact submitted T5 location for every test photo."""
    a = frame.set_index("id", verify_integrity=True).sort_index()
    b = original.set_index("id", verify_integrity=True).sort_index()
    if not a.index.equals(b.index):
        raise ValueError("Replayed and official T5 test IDs differ")
    for col, archive in [("T5_neighbor_id", "neighbor_id"), ("T5_lat_pred", "lat_pred"),
                         ("T5_lon_pred", "lon_pred")]:
        if not np.array_equal(a[col], b[archive]):
            raise ValueError(f"Replayed T5 differs from saved official {archive} on "
                             f"{int(a[col].ne(b[archive]).sum())} photos")


@torch.inference_mode()
def run(data_root, split_csv, t5_dir, output_dir, device="cuda"):
    data_root, split_csv, t5_dir, output_dir = map(Path, (data_root, split_csv, t5_dir, output_dir))
    summary = json.loads((t5_dir / "summary.json").read_text())
    asset = summary["artifacts_sha256"]
    expected = summary["inputs"]
    files = {"split": split_csv, "metadata": data_root / "meta/smapshot.parquet",
             "features": data_root / "features/clip_vitl14.npy",
             "feature_ids": data_root / "features/clip_vitl14_ids.npy"}
    digests = {k: _sha256(v) for k, v in files.items()}
    for key, digest in digests.items():
        if digest != expected[key + "_sha256"]:
            raise ValueError(f"Different frozen T5 dataset: {key}")
    assets = {name: _sha256(t5_dir / name) for name in ("T5.pt", "t5_gallery.npz", "test_predictions.parquet")}
    if any(value != asset[name] for name, value in assets.items()):
        raise ValueError("T5 checkpoint, gallery or official predictions have changed")
    receipt = {k + "_sha256": v for k, v in digests.items()}
    receipt.update(t5_sha256=assets["T5.pt"], gallery_sha256=assets["t5_gallery.npz"],
                   test_predictions_sha256=assets["test_predictions.parquet"], encoder_sha256=expected["encoder_sha256"])
    if output_dir.exists():
        previous = json.loads((output_dir / "receipt.json").read_text())
        if (any(previous.get(k) != v for k, v in receipt.items()) or
                any(_sha256(output_dir / f"{role}.parquet") != previous["splits"][role]["sha256"]
                    for role in ("val", "test_in"))):
            raise ValueError("Existing diagnostics are from different inputs or have changed")
        return output_dir / "receipt.json"
    bundle = _load_bundle(t5_dir / "T5.pt")
    if (bundle["top_k"] != TOP_K or not bundle["parent_grouping"] or bundle["input_sha256"] != digests
            or bundle["encoder_sha256"] != receipt["encoder_sha256"]):
        raise ValueError("The T5 checkpoint and dataset identifiers disagree")
    torch.set_num_threads(4)
    if torch.device(device).type == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = False
    data = load_temporal_data(data_root, split_csv, time_config=bundle["t1"]["time_config"])
    source_groups = pd.read_csv(split_csv, usecols=["id", "source_group"]).set_index("id", verify_integrity=True).source_group
    with np.load(t5_dir / "t5_gallery.npz", allow_pickle=False) as archive:
        # Cache the arrays once; .npz membership access reads the whole member again.
        gallery = {key: archive[key] for key in ("ids", "groups", "vectors", "gps", "years")}
    parent_ids = data.table.loc[data.table.split.eq("train") & data.table.id.gt(0), "id"]
    if (not np.array_equal(parent_ids, gallery["ids"])
            or _ids_hash(parent_ids) != bundle["gallery_ids_sha256"]):
        raise ValueError("The frozen gallery does not contain the expected training parents")
    t0 = restore_tower(bundle["t0"], "cpu")
    t1 = restore_tower(bundle["t1"], device)
    bases = _encode_gallery(t1, gallery["gps"], device)
    receipt["splits"] = {}
    original = pd.read_parquet(t5_dir / "test_predictions.parquet", columns=["id", "neighbor_id", "lat_pred", "lon_pred"])
    output_dir.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output_dir.parent) as temp:
        stage = Path(temp) / "diagnostics"
        stage.mkdir()
        for role in ("val", "test_in"):
            queries = data.table.loc[data.table.split.eq(role)]
            id_sha = _ids_hash(np.sort(queries.id))
            if id_sha != summary["coverage"][role]["ids_sha256"] or queries.id.le(0).any():
                raise ValueError(f"Wrong frozen T5 {role} cohort")
            print(f"{role}: replaying top {TOP_K} for {len(queries)} queries against {len(parent_ids)} parents", flush=True)
            positions = queries.feat_idx.to_numpy()
            queries_encoded = encode_images(t0, data.features, positions, 2048)
            refs, visual = exact_parent_cosine_topk(queries_encoded, gallery["vectors"], gallery["groups"],
                                                    top_k=TOP_K, device=device)
            location = _score(t1, data, positions, bases, refs, device)
            frame = winner_features(queries, source_groups, gallery, refs, visual, location, bundle["gamma"], bundle["weight"])
            if role == "test_in":
                verify_test_winners(frame, original)
            path = stage / (role + ".parquet")
            frame.to_parquet(path, index=False)
            receipt["splits"][role] = {"n": len(frame), "ids_sha256": id_sha, "sha256": _sha256(path)}
            print(f"{role}: finished {len(frame)} rows", flush=True)
        (stage / "receipt.json").write_text(json.dumps(receipt, indent=2, allow_nan=False) + "\n")
        stage.rename(output_dir)
    return output_dir / "receipt.json"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("data-root", "split-csv", "t5-dir", "output-dir"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    print(run(**vars(parser.parse_args())), flush=True)


if __name__ == "__main__":
    main()
