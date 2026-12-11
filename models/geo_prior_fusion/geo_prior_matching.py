"""Eight-grid soft targets, v10 retrieval and v22 local geometric verification."""
import argparse
from functools import lru_cache
import json
import math
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
TEMPERATURE = .07
PRIOR_RADIUS_M = 10_000
TARGET_K = 8
TARGET_SIGMA_M = 3_000
MAX_IMAGE_EDGE, SIFT_NFEATURES = 1024, 1200
RATIO_THRESHOLD, REPROJECTION_PX = .75, 4.
MIN_INLIERS, MIN_INLIER_RATIO, INLIER_SATURATION = 8, .25, 30.
MIN_HULL, EDGE_MARGIN = .015, .05


def soft_targets(photo_xy, grid_xy):
    from scipy.spatial import cKDTree

    if len(grid_xy) < TARGET_K:
        raise ValueError("At least eight grid points are required.")
    distance, indices = cKDTree(grid_xy).query(photo_xy, k=TARGET_K)
    logits = -.5 * (distance / TARGET_SIGMA_M) ** 2
    weights = np.exp(logits - logits.max(axis=1, keepdims=True))
    return indices, weights / weights.sum(axis=1, keepdims=True)


def pack_features(table, cache_path, output_path, *, reference):
    cache_ids = pd.Index(np.load(cache_path / "ids.npy", allow_pickle=False))
    features = np.load(cache_path / "features.npy", mmap_mode="r", allow_pickle=False)
    if len(cache_ids) != len(features) or not cache_ids.is_unique:
        raise ValueError("The cache must have one feature row per unique ID.")
    indices = cache_ids.get_indexer(table.id)
    if (indices < 0).any() or table.id.duplicated().any():
        raise ValueError("Requested IDs must be unique and present in the feature cache.")
    arrays = {"ids": table.id.to_numpy(), "features": features[indices]}
    if reference:
        arrays["xy"] = table[["x", "y"]].to_numpy(dtype=np.float64)
    np.savez(output_path, **arrays)


def frozen_grid_model(checkpoint, gallery, device):
    import torch
    from torch.nn.functional import linear, normalize

    state = torch.load(checkpoint, map_location=device, weights_only=True)["weights"]
    coordinates = torch.as_tensor(gallery["coord_basis"], dtype=torch.float32, device=device)
    if not torch.equal(coordinates, state["coordinates"]):
        raise ValueError("The v7 checkpoint does not match the gallery coordinate basis.")

    def layer(values, name):
        return linear(values, state[name + ".weight"], state[name + ".bias"])

    with torch.inference_mode():
        encoded = normalize(layer(layer(coordinates, "position_encoder.0").relu(), "position_encoder.2"))

    def probabilities(features):
        hidden = layer(layer(features, "image_mlp.0").relu(), "image_mlp.2")
        query = normalize(layer(hidden, "query_position"))
        return (query @ encoded.T / TEMPERATURE).softmax(dim=1)

    return probabilities


def rank_references(query_ids, features, reference_ids, reference_features, reference_xy, grid_xy,
                    probabilities, *, policy, device="cpu", batch_size=32):
    import torch

    if len(reference_ids) == 0:
        raise ValueError("Provide at least one reference photo.")
    if (not pd.Index(query_ids).is_unique or not pd.Index(reference_ids).is_unique
            or np.intersect1d(query_ids, reference_ids).size):
        raise ValueError("Query and reference IDs must be unique and disjoint.")
    if len(features) != len(query_ids) or len(reference_features) != len(reference_ids):
        raise ValueError("Feature rows must match their ID arrays.")
    if (len(grid_xy) < 2 or reference_xy.shape != (len(reference_ids), 2)
            or not np.isfinite(reference_xy).all() or not np.isfinite(grid_xy).all()):
        raise ValueError("Provide a grid and one projected coordinate per reference photo.")

    def tensor(values, dtype=torch.float32):
        return torch.as_tensor(values, dtype=dtype, device=device)

    refs = tensor(reference_features)
    norms = refs.square().sum(1).sqrt()
    if not torch.isfinite(refs).all() or (norms <= 0).any():
        raise ValueError("Reference embeddings must be nonzero and finite.")
    grid = tensor(grid_xy, torch.float64)
    # EPSG:2056 coordinates are large. Float64 and direct distances preserve the radius boundary.
    neighbors = (torch.cdist(grid, grid, compute_mode="donot_use_mm_for_euclid_dist")
                 <= PRIOR_RADIUS_M).float()
    try:
        from scipy.spatial import cKDTree
    except ImportError:
        reference_grid = []
        for coordinates in np.array_split(reference_xy, math.ceil(len(reference_xy) / 1024)):
            distance = torch.cdist(tensor(coordinates, torch.float64), grid,
                                   compute_mode="donot_use_mm_for_euclid_dist")
            reference_grid.append(distance.argmin(dim=1))
        reference_grid = torch.cat(reference_grid)
    else:
        reference_grid = tensor(cKDTree(grid_xy).query(reference_xy)[1], torch.int64)

    rows = []
    with torch.inference_mode():
        for start in range(0, len(query_ids), batch_size):
            end = start + batch_size
            query = tensor(features[start:end])
            query_norms = query.square().sum(1).sqrt()
            if not torch.isfinite(query).all() or (query_norms <= 0).any():
                raise ValueError("Query embeddings must be nonzero and finite.")
            cosine = (query @ refs.T) / (query_norms[:, None] * norms[None, :])
            top_values, top_indices = cosine.topk(min(3, len(refs)), dim=1)
            prob = probabilities(query) if callable(probabilities) else tensor(probabilities[start:end])
            if (prob.shape != (len(query), len(grid)) or (prob < 0).any()
                    or not torch.allclose(prob.sum(1), torch.ones(len(query), device=device))):
                raise ValueError("Expected normalized nonnegative query probabilities on the reference grid.")
            if policy["kind"] == "stump":
                concentration = 1 + (prob * prob.clamp_min(1e-30).log()).sum(1) / math.log(len(grid))
                weight = torch.where(concentration <= policy["threshold"], policy["low_weight"],
                                     policy["high_weight"])
            else:
                weight = torch.full((len(query),), policy["weight"], device=device)
            mass = prob @ neighbors.T
            log_prior = mass[:, reference_grid].clamp_min(1e-12).log()
            fused = cosine / TEMPERATURE + weight[:, None] * log_prior
            selected = fused.argmax(1).cpu().numpy()
            top_indices = top_indices.cpu().numpy()
            xy = reference_xy[selected]
            batch = pd.DataFrame({
                "id": query_ids[start:end], "v10_id": reference_ids[selected],
                "similarity": top_values[:, 0].cpu().numpy(), "prior_weight": weight.cpu().numpy(),
                "pred_x": xy[:, 0], "pred_y": xy[:, 1],
            })
            for k in range(top_indices.shape[1]):
                batch[f"v2_{k + 1}"] = reference_ids[top_indices[:, k]]
            rows.append(batch)
    columns = ["id", "v10_id", "similarity", "prior_weight", "pred_x", "pred_y"]
    return pd.concat(rows, ignore_index=True) if rows else pd.DataFrame(columns=columns)


@lru_cache(maxsize=256)
def image_features(path):
    import cv2
    from PIL import Image, ImageOps

    try:
        with Image.open(path) as image:
            gray = np.asarray(ImageOps.exif_transpose(image).convert("L"))
    except (OSError, ValueError):
        return None
    height, width = gray.shape
    scale = min(1., MAX_IMAGE_EDGE / max(height, width))
    if scale < 1:
        size = (max(1, round(width * scale)), max(1, round(height * scale)))
        gray = cv2.resize(gray, size, interpolation=cv2.INTER_AREA)
    points, desc = cv2.SIFT_create(nfeatures=SIFT_NFEATURES).detectAndCompute(gray, None)
    if desc is None:
        return None
    desc = np.sqrt(desc / np.maximum(desc.sum(1, keepdims=True), 1e-12)).astype(np.float32)
    points = np.array([keypoint.pt for keypoint in points], dtype=np.float32)
    uv = points / np.array(gray.shape[::-1])
    keep = ((uv >= EDGE_MARGIN) & (uv <= 1 - EDGE_MARGIN)).all(axis=1)
    return {"points": points[keep], "descriptors": desc[keep], "shape": gray.shape}


def hull_coverage(points, shape):
    import cv2

    if len(points) < 3:
        return 0.
    area = cv2.contourArea(cv2.convexHull(np.asarray(points, np.float32)))
    return float(np.clip(area / (shape[0] * shape[1]), 0, 1))

def geometry_match(query, candidate, pair_seed=0):
    import cv2

    result = dict(status='insufficient_features', geometry_score=0., n_matches=0, n_inliers=0,
                  inlier_ratio=0., coverage_query=0., coverage_candidate=0., median_symmetric_error=None)
    if query is None or candidate is None:
        return dict(result,status='image_unavailable')
    dq, dc = query['descriptors'], candidate['descriptors']
    if min(len(dq),len(dc)) < 2: return result
    matcher = cv2.BFMatcher(cv2.NORM_L2)
    def ratio_pairs(a,b):
        pairs = matcher.knnMatch(a,b,k=2)
        return {p[0].queryIdx:p[0].trainIdx for p in pairs if len(p)==2 and p[0].distance < RATIO_THRESHOLD*p[1].distance}
    forward, backward = ratio_pairs(dq,dc), ratio_pairs(dc,dq)
    matches = [(q,c) for q,c in forward.items() if backward.get(c)==q]
    result['n_matches'] = len(matches)
    if len(matches) < MIN_INLIERS: return dict(result,status='insufficient_matches')
    a = np.asarray([query['points'][q] for q,c in matches],dtype=np.float32)
    b = np.asarray([candidate['points'][c] for q,c in matches],dtype=np.float32)
    cv2.setRNGSeed(int(pair_seed) & 0x7fffffff)
    try:
        H, mask = cv2.findHomography(a,b,cv2.RANSAC,REPROJECTION_PX,maxIters=2000,confidence=.995)
        if H is None or not np.isfinite(H).all() or mask is None: return dict(result,status='no_model')
        inverse = np.linalg.inv(H)
        projected_b = cv2.perspectiveTransform(a[:,None,:],H)[:,0,:]
        projected_a = cv2.perspectiveTransform(b[:,None,:],inverse)[:,0,:]
    except (cv2.error,np.linalg.LinAlgError): return dict(result,status='degenerate_model')
    error = np.maximum(np.linalg.norm(projected_b-b,axis=1),np.linalg.norm(projected_a-a,axis=1))
    inliers = mask.ravel().astype(bool) & np.isfinite(error) & (error <= REPROJECTION_PX)
    n_inliers = int(inliers.sum()); ratio = n_inliers/len(matches)
    cq, cc = hull_coverage(a[inliers],query['shape']), hull_coverage(b[inliers],candidate['shape'])
    result.update(n_inliers=n_inliers,inlier_ratio=ratio,coverage_query=cq,coverage_candidate=cc,
                  median_symmetric_error=float(np.median(error[inliers])) if n_inliers else None)
    if n_inliers < MIN_INLIERS or ratio < MIN_INLIER_RATIO:
        return dict(result,status='weak_geometry')
    if min(cq, cc) < MIN_HULL:
        return dict(result, status='small_inlier_hull')
    confidence = min(1., n_inliers/INLIER_SATURATION)*ratio*math.sqrt(cq*cc)
    return dict(result,status='verified',geometry_score=float(np.clip(confidence,0,1)))


def verify_rankings(rankings, queries, references, *, policy, min_similarity, min_geometry):
    import cv2

    cv2.setNumThreads(1)
    queries = queries.set_index("id")
    references = references.set_index("id")
    if not (queries.index.is_unique and references.index.is_unique and rankings.id.is_unique):
        raise ValueError("Image and ranking tables must have unique IDs.")
    if len(queries.index.intersection(references.index)):
        raise ValueError("Query and reference image IDs must be disjoint.")
    if not np.isfinite(references[["x", "y"]]).all(axis=None):
        raise ValueError("Every reference must have finite coordinates.")
    prediction_rows, pair_rows = [], []
    for row in rankings.itertuples(index=False):
        output = dict(id=row.id, accepted=False, reference_id=None, pred_x=np.nan, pred_y=np.nan,
                      geometry_score=0., status="below_similarity_threshold")
        if np.isfinite(row.similarity) and row.similarity >= min_similarity:
            output["status"] = "no_candidate_passed"
            candidates = [row.v10_id]
            if policy == "best_verified":
                candidates.extend(getattr(row, f"v2_{k}", None) for k in range(1, 4))
            query = image_features(queries.at[row.id, "path"])
            for reference_id in dict.fromkeys(candidates):
                if pd.isna(reference_id) or reference_id == row.id:
                    continue
                reference = image_features(references.at[reference_id, "path"])
                seed = int(row.id) * 1009 + int(reference_id)
                match = geometry_match(query, reference, seed)
                pair_rows.append(dict(id=row.id, reference_id=reference_id, **match))
                score = match["geometry_score"]
                if (match["status"] == "verified" and score >= min_geometry
                        and score > output["geometry_score"]):
                    x, y = references.loc[reference_id, ["x", "y"]]
                    output.update(accepted=True, reference_id=reference_id, pred_x=x, pred_y=y,
                                  geometry_score=score, status="verified")
        prediction_rows.append(output)
    prediction_columns = ["id", "accepted", "reference_id", "pred_x", "pred_y", "geometry_score", "status"]
    pair_columns = ["id", "reference_id", "status", "geometry_score", "n_matches", "n_inliers",
                    "inlier_ratio", "coverage_query", "coverage_candidate", "median_symmetric_error"]
    predictions = pd.DataFrame(prediction_rows, columns=prediction_columns)
    predictions["reference_id"] = predictions["reference_id"].astype("Int64")
    return predictions, pd.DataFrame(pair_rows, columns=pair_columns)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    targets = commands.add_parser("targets", help="Generate the v7 training target indices and weights.")
    targets.add_argument("training_csv", type=Path)
    targets.add_argument("gallery_npz", type=Path)
    targets.add_argument("output_npz", type=Path)
    pack = commands.add_parser("pack", help="Align the original v2 feature cache to a photo table.")
    pack.add_argument("photos_csv", type=Path)
    pack.add_argument("cache_dir", type=Path)
    pack.add_argument("output_npz", type=Path)
    pack.add_argument("--reference", action="store_true")
    rank = commands.add_parser("rank", help="Run pure visual retrieval and geographic reranking.")
    rank.add_argument("queries_npz", type=Path)
    rank.add_argument("references_npz", type=Path)
    rank.add_argument("gallery_npz", type=Path)
    rank.add_argument("output_csv", type=Path)
    rank.add_argument("--checkpoint", type=Path)
    rank.add_argument("--selection", type=Path, default=HERE / "v10_selection.json")
    rank.add_argument("--weight", type=float, help="Use a fixed prior weight. Zero gives visual-only ranking.")
    rank.add_argument("--device", default="cpu")
    rank.add_argument("--batch-size", type=int, default=32)
    verify = commands.add_parser("verify", help="Accept reference coordinates after local alignment.")
    verify.add_argument("rankings_csv", type=Path)
    verify.add_argument("query_images_csv", type=Path)
    verify.add_argument("reference_images_csv", type=Path)
    verify.add_argument("output_csv", type=Path)
    verify.add_argument("--pairs", type=Path)
    verify.add_argument("--policy", choices=["v10_only", "best_verified"], default="best_verified")
    verify.add_argument("--selection", type=Path, default=HERE / "v22_selection.json")
    args = parser.parse_args()

    if args.command == "targets":
        training = pd.read_csv(args.training_csv)
        with np.load(args.gallery_npz, allow_pickle=False) as gallery:
            indices, weights = soft_targets(training[["x", "y"]].to_numpy(), gallery["xy"])
        np.savez_compressed(args.output_npz, ids=training.id.to_numpy(), indices=indices, weights=weights)
    elif args.command == "pack":
        pack_features(pd.read_csv(args.photos_csv), args.cache_dir, args.output_npz,
                      reference=args.reference)
    elif args.command == "rank":
        if args.batch_size < 1:
            parser.error("--batch-size must be positive.")
        with (
            np.load(args.queries_npz, allow_pickle=False) as queries,
            np.load(args.references_npz, allow_pickle=False) as references,
            np.load(args.gallery_npz, allow_pickle=False) as gallery,
        ):
            if args.checkpoint:
                probabilities = frozen_grid_model(args.checkpoint, gallery, args.device)
            elif "probabilities" in queries:
                probabilities = queries["probabilities"]
            else:
                parser.error("Supply --checkpoint or include probabilities in the query NPZ.")
            if args.weight is None:
                policy = json.loads(args.selection.read_text())["deployed"]
            else:
                policy = dict(kind="fixed", weight=args.weight)
            result = rank_references(queries["ids"], queries["features"], references["ids"],
                                     references["features"], references["xy"], gallery["xy"],
                                     probabilities, policy=policy, device=args.device,
                                     batch_size=args.batch_size)
        result.to_csv(args.output_csv, index=False)
    else:
        settings = json.loads(args.selection.read_text())
        result, pairs = verify_rankings(
            pd.read_csv(args.rankings_csv), pd.read_csv(args.query_images_csv),
            pd.read_csv(args.reference_images_csv), policy=args.policy,
            min_similarity=settings["visual_similarity_min"],
            min_geometry=settings["thresholds"][f"{args.policy}/5km/0.90"],
        )
        result.to_csv(args.output_csv, index=False)
        if args.pairs:
            pairs.to_csv(args.pairs, index=False)


if __name__ == "__main__":
    main()
