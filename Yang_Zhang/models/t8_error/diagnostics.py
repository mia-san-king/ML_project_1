"""Replay a frozen T5 visual shortlist and measure how its references support the winner."""
import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd

from models.clip_regression.scripts.compare_t1 import _errors
from models.geoclip_time.scripts.rerank_references import _ids_hash, _sha256
from scripts.augmentation.parent_retrieval import exact_parent_cosine_topk


TOP_K = 50
# CPU and CUDA matmul can exchange the order of indistinguishable float32 cosines.
RANK_TOLERANCE = 1e-6
DIAGNOSTIC_COLUMNS = (
    "t5_visual_top1", "t5_visual_top1_minus_top2", "t5_visual_top1_minus_50", "t5_visual_std",
    "t5_winner_visual_score", "t5_candidate_median_km", "t5_candidate_p90_km",
    "t5_candidate_within5_frac", "t5_candidate_within25_frac",
)
WINNER_COLUMNS = ("id", "T5_neighbor_id", "T5_lat_pred", "T5_lon_pred", "t5_visual_rank")


def _winner_positions(ids, scores, winners, ranks):
    n = len(ids)
    if winners.shape != (n,) or ranks.shape != (n,) or winners.dtype.kind not in "iu" or ranks.dtype.kind not in "iu":
        raise ValueError("Expected one integer winner ID and visual rank per query")
    if np.any((ranks < 1) | (ranks > TOP_K)):
        raise ValueError("Recorded winner rank outside the visual shortlist")
    matches = ids == winners[:, None]
    if (matches.sum(axis=1) != 1).any():
        raise ValueError("A saved T5 winner is missing from its replayed visual shortlist")
    positions = matches.argmax(axis=1)
    row = np.arange(n)
    if (np.abs(scores[row, positions] - scores[row, ranks-1]) > RANK_TOLERANCE).any():
        raise ValueError("Recorded winner visual rank disagrees with replay beyond float32 tie tolerance")
    return positions


def shortlist_diagnostics(parent_ids, coords, visual_scores, winner_ids, visual_ranks):
    """Summarize 50 distinct training parents in decreasing visual-score order.

    Distances run from the T5 winner to each reference, including its own zero.
    Co-located photo IDs remain distinct. Archive rank discrepancies are accepted
    only within the stated cosine tolerance and always retain the saved winner ID.
    No query ground-truth coordinate is used.
    """
    ids = np.asarray(parent_ids)
    gps = np.asarray(coords, dtype=np.float64)
    scores = np.asarray(visual_scores, dtype=np.float64)
    if ids.ndim != 2 or ids.shape[1] != TOP_K or gps.shape != (*ids.shape, 2) or scores.shape != ids.shape:
        raise ValueError("Expected 50 candidate parent IDs, coordinates and visual scores per query")
    if ids.dtype.kind not in "iu" or (ids<=0).any() or (np.diff(np.sort(ids, axis=1), axis=1)==0).any():
        raise ValueError("Each shortlist must contain 50 distinct positive original-photo IDs")
    if (not np.isfinite(scores).all() or (np.abs(scores) > 1.00001).any() or (np.diff(scores, axis=1) > 0).any()
            or not np.isfinite(gps).all() or (np.abs(gps) > [90., 180.]).any()):
        raise ValueError("Invalid GPS or unsorted/nonfinite cosine scores in the candidate list")
    positions = _winner_positions(ids, scores, np.asarray(winner_ids), np.asarray(visual_ranks))
    row = np.arange(len(ids))
    anchor = gps[row, positions]
    km = _errors(np.repeat(anchor, TOP_K, axis=0), gps.reshape(-1, 2)).reshape(ids.shape)
    values = [scores[:,0], scores[:,0]-scores[:,1], scores[:,0]-scores[:,-1], scores.std(axis=1),
              scores[row,positions], np.median(km,axis=1), np.quantile(km,.90,axis=1),
              (km<=5.).mean(axis=1), (km<=25.).mean(axis=1)]
    return pd.DataFrame(dict(zip(DIAGNOSTIC_COLUMNS, values)))


def predict_t5_with_diagnostics(*, model_path, gallery_path, feature, date_min=None, date_max=None, device="cpu"):
    """Run the project's T5 once and return its winner fields and independent error-model inputs."""
    from models.t5_reranker import predict_photo as t5

    def collect(ids, gps, scores, position):
        diagnostics.update(shortlist_diagnostics(ids[None], gps[None], scores[None],
                           np.array([ids[position]]), np.array([position+1])).iloc[0].to_dict())

    diagnostics = {}
    query = t5._load_query(feature)
    bundle = t5._load_bundle(model_path)
    with np.load(gallery_path,allow_pickle=False) as gallery:
        result = t5._score_photo(bundle, gallery, query, date_min, date_max, device, on_shortlist=collect)
    return {**result, **diagnostics}


def _digest(path, expected):
    value = _sha256(path)
    if value != expected:
        raise ValueError(f"Input fingerprint mismatch: {path}")
    return value


def _find_split(fold, expected):
    locations = (fold.parent/"splits"/(fold.name+".csv.gz"), fold.parent.parent/"splits"/(fold.name+".csv.gz"),
                 fold.parent/(fold.name+".csv.gz"))
    for path in locations:
        if path.is_file() and _sha256(path) == expected:
            return path
    raise ValueError(f"No matching split fingerprint for {fold.name}: {locations}")


def _gallery_rows(dataset, split_path, cache_ids):
    roles = pd.read_csv(split_path, usecols=["id","split"]).set_index("id",verify_integrity=True).loc[cache_ids,"split"]
    refs = cache_ids[roles.eq("train").to_numpy()]
    queries = cache_ids[roles.eq("query").to_numpy()]
    parent_ids = refs[refs>0]
    groups = pd.Index(parent_ids).get_indexer(np.abs(refs))
    if (groups<0).any() or (queries<=0).any():
        raise ValueError("Invalid gallery parent grouping or synthetic query")
    gps = pd.read_parquet(dataset/"meta/smapshot.parquet",columns=["id","latitude","longitude"])
    coords = gps.set_index("id",verify_integrity=True).loc[parent_ids,["latitude","longitude"]].to_numpy(dtype=float)
    return parent_ids, groups, coords, queries


def _replay(bundle, gallery, raw_features, cache_ids, split_path, dataset, predictions, device):
    import torch
    from models.t5_reranker import predict_photo as t5
    from models.t5_reranker.candidates import encode_images

    parents, groups, coords, query_ids = _gallery_rows(dataset, split_path, cache_ids)
    np.testing.assert_array_equal(gallery["ids"], parents, err_msg="Different original training parents")
    np.testing.assert_array_equal(gallery["gps"], coords, err_msg="Different training parent GPS")
    np.testing.assert_array_equal(gallery["groups"], groups, err_msg="Different diffusion-parent groups")
    if _ids_hash(parents) != bundle["gallery_ids_sha256"] or set(query_ids) != set(predictions.id):
        raise ValueError("Gallery or saved query IDs differ from the original expert split")
    parent_index = pd.Index(parents).get_indexer(predictions.T5_neighbor_id)
    if (parent_index<0).any() or predictions.id.duplicated().any():
        raise ValueError("Invalid expert winner or duplicate saved query IDs")
    np.testing.assert_array_equal(coords[parent_index], predictions[["T5_lat_pred","T5_lon_pred"]].to_numpy(),
                                  err_msg="Saved winner coordinates do not match the reference")
    model = t5.restore_tower(bundle["t0"],"cpu").eval()
    query_indices = pd.Index(cache_ids).get_indexer(predictions.id)
    with torch.inference_mode():
        queries = encode_images(model,raw_features,query_indices,2048)
    refs, visual = exact_parent_cosine_topk(queries,gallery["vectors"],groups,top_k=TOP_K,device=device)
    result, changed = [], 0
    winners = predictions.T5_neighbor_id.to_numpy()
    ranks = predictions.t5_visual_rank.to_numpy()
    for start in range(0,len(predictions),1024):
        sl = slice(start,start+1024)
        parent_idxs = refs[sl]
        ids = parents[parent_idxs]
        result.append(shortlist_diagnostics(ids,coords[parent_idxs],visual[sl],winners[sl],ranks[sl]))
        actual_ids_at_recorded_rank = ids[np.arange(len(ids)),ranks[sl]-1]
        changed += int((actual_ids_at_recorded_rank!=winners[sl]).sum())
    frame = pd.concat(result,ignore_index=True)
    frame.insert(0,"id",predictions.id.to_numpy())
    return frame, changed


def extract_fold(fold_dir, dataset, output_dir, device="cuda"):
    """Write a resumable, fingerprinted cache for one completed Gao expert fold."""
    import torch
    from models.t5_reranker import predict_photo as t5

    fold, dataset = Path(fold_dir), Path(dataset)
    result = Path(output_dir) / fold.name
    experts = fold/"experts"
    receipt = json.loads((experts/"summary.json").read_text(encoding="utf-8"))
    model_path = experts/"T5.pt"
    bundle = t5._load_bundle(model_path)
    gallery_path = experts/"t5_gallery.npz"
    predictions_path = experts/"predictions.parquet"
    if (receipt["top_k"] != TOP_K or bundle["top_k"] != TOP_K or not bundle["parent_grouping"]
            or bundle["gallery_ids_sha256"] != receipt["gallery_ids_sha256"]
            or bundle["t0_source_sha256"] != receipt["inputs"]["T0"]
            or bundle["t1_source_sha256"] != receipt["inputs"]["T1"]
            or bundle["gamma"] != receipt["gamma"] or bundle["weight"] != receipt["weight"]):
        raise ValueError("T5 winner provenance differs from the saved expert fold")
    stamps = bundle["input_sha256"]
    split_hash = receipt["inputs"]["split_sha256"]
    if split_hash != stamps["split"]:
        raise ValueError("T5 and saved predictions use different split fingerprints")
    split_path = _find_split(fold,split_hash)
    feature_path = dataset/"features/clip_vitl14.npy"
    ids_path = dataset/"features/clip_vitl14_ids.npy"
    source = {"feature_sha256":_digest(feature_path,stamps["features"]), "feature_ids_sha256":_digest(ids_path,stamps["feature_ids"]),
              "metadata_sha256":_digest(dataset/"meta/smapshot.parquet",stamps["metadata"]), "split_sha256":split_hash,
              "predictions_sha256":_digest(predictions_path,receipt["predictions_sha256"]),
              "t5_sha256":_sha256(model_path), "t0_sha256":bundle["t0_source_sha256"],
              "gallery_sha256":_sha256(gallery_path) if gallery_path.is_file() else None,
              "diagnostics_source_sha256":_sha256(Path(__file__)), "device":device}
    if result.exists():
        saved = json.loads((result/"receipt.json").read_text(encoding="utf-8"))
        if saved["inputs"]!=source:
            raise ValueError(f"Existing T8 cache has different fingerprints: {result}")
        _digest(result/"diagnostics.parquet",saved["diagnostics_sha256"])
        return saved
    predictions = pd.read_parquet(predictions_path,columns=list(WINNER_COLUMNS))
    if not len(predictions) or len(predictions)!=receipt["query_count"] or _ids_hash(predictions.id)!=receipt["query_ids_sha256"]:
        raise ValueError("Query IDs differ from the saved T5 expert receipt")
    raw_features = np.load(feature_path,mmap_mode="r",allow_pickle=False)
    cache_ids = np.load(ids_path,allow_pickle=False)
    if (cache_ids.ndim!=1 or cache_ids.dtype.kind!="i" or not pd.Index(cache_ids).is_unique
            or raw_features.shape!=(len(cache_ids),768)):
        raise ValueError("Feature cache dimensions or ordered ID layout is invalid")
    torch.set_num_threads(4)
    if gallery_path.is_file():
        with np.load(gallery_path, allow_pickle=False) as gallery:
            frame, changed = _replay(bundle,gallery,raw_features,cache_ids,split_path,dataset,predictions,device)
    else:
        gallery = t5.prepare_gallery(bundle,dataset,split_path)
        frame, changed = _replay(bundle,gallery,raw_features,cache_ids,split_path,dataset,predictions,device)
    result.parent.mkdir(parents=True,exist_ok=True)
    with TemporaryDirectory(dir=result.parent) as temp:
        stage = Path(temp)/"cache"
        stage.mkdir()
        frame.to_parquet(stage/"diagnostics.parquet",index=False)
        report = {"fold":fold.name,"n":len(frame),"inputs":source,"query_ids_sha256":_ids_hash(frame.id),
                  "diagnostics_sha256":_sha256(stage/"diagnostics.parquet"),"columns":list(DIAGNOSTIC_COLUMNS),
                  "gallery_rebuilt":not gallery_path.is_file(),"near_tied_rank_changes":changed,
                  "rank_cosine_tolerance":RANK_TOLERANCE,"top_k_distinct_parents":TOP_K}
        (stage/"receipt.json").write_text(json.dumps(report,indent=2,allow_nan=False)+"\n",encoding="utf-8")
        stage.rename(result)
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fold-root",type=Path,required=True)
    parser.add_argument("--data-root",type=Path,required=True)
    parser.add_argument("--output",type=Path,required=True)
    parser.add_argument("--fold",nargs="+",help="One or more completed folds; defaults to all expert summaries.")
    parser.add_argument("--device",choices=("cuda","cpu"),default="cuda")
    args = parser.parse_args()
    names = args.fold or sorted(p.parents[1].name for p in args.fold_root.glob("*/experts/summary.json"))
    if not names:
        parser.error("No completed T5 folds found")
    for name in names:
        report = extract_fold(args.fold_root/name,args.data_root,args.output,device=args.device)
        print(f"{name}: created or verified {report['n']} query rows",flush=True)
