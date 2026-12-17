"""Build covered-region development rows using canton-held-out Gao T5 experts.

Only the retrieval gallery is replaced with the original official training
gallery. Each query uses towers and reranking coefficients fitted outside
its canton, and must simultaneously be in the official validation split.
"""
import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd
import torch

from models.clip_regression.scripts.compare_t1 import _errors
from models.geoclip_time.lib.temporal_data import load_temporal_data
from models.geoclip_time.scripts.rerank_references import _ids_hash, _sha256, dates_to_retrieval_years
from models.t5_reranker.candidates import encode_images, year_scores
from models.t5_reranker.predict_photo import _load_bundle
from models.t5_reranker.rerank import _encode_gallery, _score, choose_candidates, restore_tower
from models.t8_error.diagnostics import TOP_K, shortlist_diagnostics
from scripts.augmentation.parent_retrieval import exact_parent_cosine_topk, parent_reference_layout


OFFICIAL_SPLIT_SHA = "de72e4ef2119f2712b33ac528deee69cf48c94b04887f0cfcaa429073ef42f4b"
OFFICIAL_PARENTS_SHA = "e704cdc01a645a4056fa4fc065cfcbed2b56018102ec39dbfb052ccda7bad182"
DATA_FILES = {"metadata": "meta/smapshot.parquet", "features": "features/clip_vitl14.npy",
              "feature_ids": "features/clip_vitl14_ids.npy"}


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def check_queries(queries, official, fold):
    ids = queries.id
    if ids.duplicated().any() or (ids <= 0).any() or not ids.isin(official.index).all():
        raise ValueError("Missing, duplicate or synthetic development query")
    if not official.loc[ids, "split"].eq("val").all():
        raise ValueError("Development queries must be original official validation photos")
    if not ids.isin(fold.index).all() or not fold.loc[ids, "split"].eq("query").all():
        raise ValueError("Every photo must have been a held-out query for its own frozen canton expert")
    if not np.array_equal(queries.block, official.loc[ids, "block"]):
        raise ValueError("Query geographic blocks differ from the canonical split")


def score_rows(queries, parents, coords, indices, visual, parent_years, query_years, location, gamma, weight):
    base = year_scores(visual, query_years, parent_years[indices], gamma)
    rank = choose_candidates(base, location, weight)
    rows = np.arange(len(queries))
    winners = indices[rows, rank]
    pred_coords = coords[winners]
    frame = queries.reset_index(drop=True).copy()
    frame["T5_neighbor_id"] = parents[winners]
    frame["T5_lat_pred"], frame["T5_lon_pred"] = pred_coords.T
    frame["t5_visual_rank"] = rank + 1
    frame["t5_t3_score"] = base[rows, rank]
    frame["t5_location_cosine"] = location[rows, rank]
    frame["T5_error_km"] = _errors(frame[["latitude", "longitude"]].to_numpy(), pred_coords)
    stats = shortlist_diagnostics(parents[indices], coords[indices], visual, parents[winners], rank + 1)
    return pd.concat([frame, stats], axis=1)


def years(rows):
    intervals = pd.MultiIndex.from_frame(rows[["date_shot_min", "date_shot_max"]])
    codes, unique = intervals.factorize(sort=False)
    values, _ = dates_to_retrieval_years(unique.get_level_values(0), unique.get_level_values(1))
    return values[codes]


@torch.inference_mode()
def build_fold(queries, data, refs, parents, groups, parent_years, bundle, device):
    t0 = restore_tower(bundle["t0"], "cpu")
    t1 = restore_tower(bundle["t1"], device)
    gallery = encode_images(t0, data.features, refs.feat_idx.to_numpy(), 2048)
    positions = queries.feat_idx.to_numpy()
    query_vectors = encode_images(t0, data.features, positions, 2048)
    indices, visual = exact_parent_cosine_topk(query_vectors, gallery, groups, top_k=TOP_K, device=device)
    coords = parents[["latitude", "longitude"]].to_numpy(dtype=np.float64)
    # A location embedding only depends on its coordinates. Evaluate each
    # requested parent's location base once, then apply query-specific time.
    selected, inverse = np.unique(indices, return_inverse=True)
    bases = _encode_gallery(t1, coords[selected], device)
    location = _score(t1, data, positions, bases, inverse.reshape(indices.shape), device)
    columns = ["id", "block", "group", "source_group", "region", "latitude", "longitude"]
    return score_rows(queries[columns], parents.id.to_numpy(), coords, indices, visual,
                      parent_years, years(queries), location, bundle["gamma"], bundle["weight"])


def run(*, data_root, official_split, canton_root, eligible, output, device, fold=None):
    data_root, official_split, canton_root, eligible, output = map(
        Path, (data_root, official_split, canton_root, eligible, output))
    if _sha256(official_split) != OFFICIAL_SPLIT_SHA:
        raise ValueError("Wrong official Gao training gallery split")
    cache = read(data_root / "cache_receipt.json")["files"]
    files = {key: _sha256(data_root / rel) for key, rel in DATA_FILES.items()}
    if any(files[k] != cache[rel] for k, rel in DATA_FILES.items()):
        raise ValueError("Development features or source metadata differ from the frozen Gao cache")
    torch.set_num_threads(4)
    if torch.device(device).type == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = False
    data = load_temporal_data(data_root, official_split)
    official = data.table.set_index("id", drop=False)
    refs = data.table.loc[data.table.split.eq("train")].reset_index(drop=True)
    original_rows, groups = parent_reference_layout(refs)
    parents = refs.iloc[original_rows]
    if _ids_hash(parents.id) != OFFICIAL_PARENTS_SHA:
        raise ValueError("Canonical reference parents or their tie-breaking order changed")
    parent_years = years(parents)
    pool = pd.read_parquet(eligible, columns=["id", "block", "group", "region"])
    pool["source_group"] = pool["group"]
    if pool.empty or pool.isna().any().any() or pool.id.duplicated().any() or pool.group.duplicated().any():
        raise ValueError("Eligibility must retain exactly one query per clean source group")
    if pool.id.isin(parents.id).any() or not official.loc[pool.id, "split"].eq("val").all():
        raise ValueError("A development query overlaps the reference parents or has an invalid role")
    source = canton_root / "splits" / "manifest.json"
    layout = read(source)
    if layout["reserve_canton"] != "Graubünden":
        raise ValueError("Unexpected reserved canton")
    allowed = {name for name, spec in layout["regions"].items() if spec["role"] == "development"}
    listed = set(pool.region)
    if not listed <= allowed or (fold is not None and fold not in listed):
        raise ValueError("Eligibility includes a reserved/unknown canton or requested fold has no queries")
    signatures = {"eligible_sha256": _sha256(eligible), "layout_sha256": _sha256(source),
                  "official_split_sha256": OFFICIAL_SPLIT_SHA, "gallery_parent_ids_sha256": OFFICIAL_PARENTS_SHA,
                  "prepare_sha256": _sha256(Path(__file__)), "dataset": files, "device": device}
    output.mkdir(parents=True, exist_ok=True)
    folds = [fold] if fold else sorted(listed, key=lambda name: (pool.region.eq(name).sum(), name))
    for name in folds:
        spec = layout["regions"][name]
        split = canton_root / "splits" / spec["file"]
        experts = canton_root / "folds" / name / "experts"
        summary = read(experts / "summary.json")
        if not (_sha256(split) == spec["split_sha256"] == summary["inputs"]["split_sha256"]):
            raise ValueError("Canton expert or split was replaced")
        queries = pool.loc[pool.region.eq(name)].sort_values("id").reset_index(drop=True)
        roles = pd.read_csv(split, usecols=["id", "split"]).set_index("id", verify_integrity=True)
        check_queries(queries, official, roles)
        queries = queries.join(official[["latitude", "longitude", "feat_idx", "date_shot_min", "date_shot_max"]],
                               on="id", validate="one_to_one")
        bundle_path = experts / "T5.pt"
        provenance = {**signatures, "T5_sha256": _sha256(bundle_path), "query_ids_sha256": _ids_hash(queries.id),
                      "fold_split_sha256": spec["split_sha256"], "expert_summary_sha256": _sha256(experts/"summary.json")}
        dst = output / name
        if dst.exists():
            receipt = read(dst / "receipt.json")
            if receipt["inputs"] != provenance or receipt["predictions_sha256"] != _sha256(dst / "predictions.parquet"):
                raise ValueError(f"Existing development predictions differ for {name}")
            continue
        bundle = _load_bundle(bundle_path)
        if (bundle["top_k"] != TOP_K or not bundle["parent_grouping"]
                or bundle["gamma"] != summary["gamma"] or bundle["weight"] != summary["weight"]
                or bundle["t0_source_sha256"] != summary["inputs"]["T0"]
                or bundle["t1_source_sha256"] != summary["inputs"]["T1"]
                or bundle["input_sha256"] != {**files, "split": spec["split_sha256"]}
                or bundle["rerank_validation_sha256"] != summary["rerank_validation_sha256"]
                or any(bundle[t]["time_config"] != data.audit["dates"]["config"] for t in ("t0","t1"))):
            raise ValueError(f"Checkpoint configuration/source mismatch: {name}")
        print(f"{name}: computing {len(queries)} held-out queries against {len(parents)} parents", flush=True)
        rows = build_fold(queries, data, refs, parents, groups, parent_years, bundle, device)
        with TemporaryDirectory(dir=output) as tmp:
            stage = Path(tmp) / "fold"
            stage.mkdir()
            rows.to_parquet(stage / "predictions.parquet", index=False)
            receipt = {"inputs": provenance, "query_count": len(rows), "hits_5km": int(rows.T5_error_km.le(5).sum()),
                       "predictions_sha256": _sha256(stage / "predictions.parquet"),
                       "gallery_parents": len(parents), "gallery_rows": len(refs)}
            (stage / "receipt.json").write_text(json.dumps(receipt, indent=2) + "\n", encoding="utf-8")
            stage.rename(dst)
        print(f"{name}: saved {len(rows)} photos, {receipt['hits_5km']} within 5 km", flush=True)
    if fold is None:
        result = pd.concat([pd.read_parquet(output/name/"predictions.parquet") for name in sorted(listed)],
                           ignore_index=True).sort_values("id").reset_index(drop=True)
        if not np.array_equal(result.id, np.sort(pool.id)):
            raise RuntimeError("Completed folds do not cover exactly the eligibility list")
        # An interrupted final write leaves the per-fold caches usable on restart.
        with TemporaryDirectory(dir=output) as tmp:
            merged = Path(tmp) / "development.parquet"
            result.to_parquet(merged, index=False)
            merged.replace(output/"development.parquet")
        print(f"Saved {len(result)} development predictions to {output}", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("data-root", "official-split", "canton-root", "eligible", "output"):
        parser.add_argument("--" + name, required=True, type=Path)
    parser.add_argument("--device", choices=["cpu", "cuda"], default="cuda")
    parser.add_argument("--fold", help="Optional single-canton precomputation")
    run(**vars(parser.parse_args()))
