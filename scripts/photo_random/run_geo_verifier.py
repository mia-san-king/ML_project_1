"""Calibrate V22 on validation geometry and verify V10/top-three visual candidates on the complete test cohort.

Use --stage plan to enumerate originals to transfer, then --stage verify with one
or more --image-root folders (canonical ####/id.jpg or flat id.jpg).
"""
import argparse
from concurrent.futures import ThreadPoolExecutor
import json
import sys
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from models.geo_prior_fusion.geo_prior_matching import geometry_match, image_features
from scripts.photo_random.run_geo_prior import (RELEASE, release_for_encoder, atomic, error_summary, file_hash,
                                               ids_hash, save_json)
from pyproj import Transformer

POLICIES = ("v10_only", "best_verified")
CANDIDATES = ["v10_id", "v2_1", "v2_2", "v2_3"]
SEED = 20261222


def load_cohorts(geo, split):
    config = json.loads((geo / "geo_config.json").read_text())
    if file_hash(split) != config["inputs"]["split_sha256"]:
        raise ValueError("V10 output belongs to another split")
    manifest = pd.read_csv(split, usecols=["id", "split"]).set_index("id").split
    rankings = {}
    for tag, role in [("val", "val"), ("test", "test_in")]:
        raw = pd.read_csv(geo / f"{tag}_v10.csv.gz", usecols=["id", "similarity", *CANDIDATES])
        frame = raw.sort_values("id").reset_index(drop=True)
        if (len(frame) != config["cohorts"][role] or not frame.id.is_unique or not frame.id.gt(0).all()
                or not manifest.reindex(frame.id).eq(role).all() or not np.isfinite(frame.similarity).all()):
            raise ValueError(f"Invalid V10 {role} IDs or similarities")
        refs = np.unique(frame[CANDIDATES].to_numpy())
        if not np.all(refs > 0) or not manifest.reindex(refs).eq("train").all():
            raise ValueError("V22 candidates must be real training photographs")
        rankings[tag] = frame
    dataset, scores = release_for_encoder(config["inputs"]["encoder_sha256"])
    digest = json.loads((scores / "report_metrics.json").read_text())["test_ids_sha256"]
    expected = json.loads((dataset / "summary.json").read_text())["counts"]["roles"]["val"]
    if "ids_sha256" in expected and ids_hash(rankings["val"].id) != expected["ids_sha256"]:
        raise ValueError("V22 validation IDs differ from the selected release")
    if ids_hash(rankings["test"].id) != digest:
        raise ValueError("V22 test IDs differ from T5")
    return rankings


def plan(rankings, max_calibration=3072):
    cutoff = float(rankings["val"].similarity.quantile(.8))
    pool = rankings["val"][rankings["val"].similarity.ge(cutoff)]
    calibration = pool.sample(n=min(max_calibration, len(pool)), random_state=SEED).sort_values("id")
    test_checked = rankings["test"][rankings["test"].similarity.ge(cutoff)]
    needed = np.unique(pd.concat([calibration, test_checked])[["id", *CANDIDATES]].to_numpy())
    return cutoff, calibration, test_checked, needed


def locate_images(ids, roots):
    paths = {}
    missing = []
    for photo_id in map(int, ids):
        name = f"{photo_id}.jpg"
        suffixes = (Path(f"{photo_id // 1000:04d}") / name, Path(name))
        possible = (root / suffix for root in roots for suffix in suffixes)
        path = next((item for item in possible if item.is_file()), None)
        if path is None:
            missing.append(photo_id)
        else:
            paths[photo_id] = path
    return paths, missing


def image_paths(ids, roots):
    paths, missing = locate_images(ids, roots)
    if missing:
        raise FileNotFoundError(f"Missing {len(missing)}/{len(ids)} required originals. First IDs: {missing[:12]}")
    return paths


def read_image(path):
    data = image_features(str(path))
    if data is None:
        # No local descriptors is valid. Decode errors are data failures, not low confidence.
        with Image.open(path) as image:
            image.load()
    return data


def verify_row(row, paths):
    query = read_image(paths[row.id])
    result = {"id": row.id, "v10_only_id": row.v10_id, "v10_only_score": 0.,
              "best_verified_id": row.v10_id, "best_verified_score": 0.}
    for ref in dict.fromkeys(getattr(row, col) for col in CANDIDATES):
        match = geometry_match(query, read_image(paths[ref]), int(row.id) * 1009 + int(ref))
        if match["status"] == "verified":
            score = match["geometry_score"]
            if ref == row.v10_id:
                result["v10_only_score"] = score
            if score > result["best_verified_score"]:
                result["best_verified_score"], result["best_verified_id"] = score, ref
    return result


def evidence(cohort, paths, out, tag, workers):
    folder = out / (tag + "_evidence_chunks")
    folder.mkdir(exist_ok=True)
    chunks = []
    with ThreadPoolExecutor(max_workers=workers) as pool:
        for start in range(0, len(cohort), 128):
            rows = cohort.iloc[start:start + 128]
            path = folder / f"{start:06}.csv"
            if path.exists():
                part = pd.read_csv(path, float_precision="round_trip")
                if not np.array_equal(part.id, rows.id):
                    raise ValueError("V22 chunk query ID mismatch")
            else:
                part = pd.DataFrame(pool.map(lambda row: verify_row(row, paths), rows.itertuples(index=False)))
                atomic(path, lambda handle: part.to_csv(handle, index=False))
            chunks.append(part)
            if start % 1024 == 0:
                print(f"V22 {tag}: {start+len(rows)}/{len(cohort)}", flush=True)
    if not chunks:
        return pd.DataFrame(columns=["id", "v10_only_id", "v10_only_score", "best_verified_id", "best_verified_score"])
    return pd.concat(chunks, ignore_index=True)


def choose_threshold(score, hit, target, minimum=30):
    score, hit = np.asarray(score), np.asarray(hit, dtype=bool)
    valid = np.flatnonzero(score > 0)
    if len(valid) < minimum:
        return None
    order = valid[np.argsort(-score[valid], kind="stable")]
    sorted_scores = score[order]
    counts = np.arange(1, len(order)+1)
    last_tie = np.r_[sorted_scores[:-1] != sorted_scores[1:], True]
    eligible = np.flatnonzero(last_tie & (counts >= minimum) & (np.cumsum(hit[order]) / counts >= target))
    return float(sorted_scores[eligible[-1]]) if len(eligible) else None


def all_rows(queries, verified):
    frame = queries[["id", "v10_id", "similarity"]].merge(verified, how="left", on="id", validate="one_to_one")
    for policy in POLICIES:
        frame[f"{policy}_score"] = frame[f"{policy}_score"].fillna(0.).astype(float)
        frame[f"{policy}_id"] = frame[f"{policy}_id"].fillna(frame.v10_id).astype(np.int64)
    return frame


def errors(positions, query_ids, ref_ids):
    query = positions.loc[query_ids, ["x", "y"]].to_numpy()
    reference = positions.loc[ref_ids, ["x", "y"]].to_numpy()
    return np.linalg.norm(query - reference, axis=1) / 1000.


def thresholds_for(calibration, positions):
    thresholds = {}
    for policy in POLICIES:
        score = calibration[f"{policy}_score"].to_numpy()
        km = errors(positions, calibration.id, calibration[f"{policy}_id"])
        for radius in (5, 25):
            for target in (.80, .90):
                thresholds[f"{policy}/{radius}km/{target:.2f}"] = choose_threshold(score, km <= radius, target)
    return thresholds


def test_results(test, selection, positions):
    output = test.copy()
    results, selective = {}, {}
    for policy in POLICIES:
        score = test[f"{policy}_score"].to_numpy()
        km = errors(positions, test.id, test[f"{policy}_id"])
        verified = test.loc[score > 0].sort_values([f"{policy}_score", "id"], ascending=[False, True])
        selective[policy] = {}
        for fraction in (.01, .05):
            n = max(1, round(len(test) * fraction))
            accepted = verified.index[:n]
            selective[policy][f"{fraction:.0%}"] = dict(requested=n, positive_geometry=len(verified),
                enough_verified=len(verified) >= n,
                actual=error_summary(km[accepted]) if len(verified) >= n else None)
        for radius in (5, 25):
            for target in (.80, .90):
                key = f"{policy}/{radius}km/{target:.2f}"
                threshold = selection[key]
                keep = (score >= threshold) if threshold is not None else np.zeros(len(test), dtype=bool)
                output["accept_" + key.replace("/", "_")] = keep
                results[key] = dict(test_denominator=len(test), accepted=int(keep.sum()),
                                    coverage=float(keep.mean()), threshold=threshold, actual=error_summary(km[keep]),
                                    within_target_radius=int(np.count_nonzero(km[keep] <= radius)))
    # Publish the same operating point as the released V22 command. Abstentions have no coordinates.
    accepted = output["accept_best_verified_5km_0.90"].to_numpy()
    ref = positions.loc[output.best_verified_id]
    output["accepted"] = accepted
    output["reference_id"] = output.best_verified_id.where(accepted).astype("Int64")
    output["lat_pred"] = np.where(accepted, ref.latitude.to_numpy(), np.nan)
    output["lon_pred"] = np.where(accepted, ref.longitude.to_numpy(), np.nan)
    return output, dict(deployed="best_verified/5km/0.90", operating_points=results, top_positive_geometry=selective)


def run(args):
    out = args.out
    rankings = load_cohorts(args.geo_out, args.splits)
    cutoff, calibration, test_checked, needed = plan(rankings)
    hashes = {tag: file_hash(args.geo_out / f"{tag}_v10.csv.gz") for tag in rankings}
    spec = dict(ranking_sha256=hashes, needed_ids_sha256=ids_hash(needed), n_originals=len(needed),
                similarity_min=cutoff, calibration=len(calibration), test_denominator=len(rankings["test"]),
                test_checked=len(test_checked), implementation=file_hash(Path(__file__)))
    if (out / "plan.json").exists() and json.loads((out / "plan.json").read_text()) != spec:
        raise ValueError("V22 plan or inputs changed; use a separate output folder")
    save_json(out / "plan.json", spec)
    atomic(out / "required_images.csv", lambda handle: pd.DataFrame({"id": needed}).to_csv(handle, index=False))
    print(spec, flush=True)
    if args.stage == "plan":
        if args.image_root:
            _, missing = locate_images(needed, args.image_root)
            atomic(out / "missing_images.csv", lambda handle: pd.DataFrame(
                {"id": missing}, dtype="int64").to_csv(handle, index=False))
            print(f"{len(missing)}/{len(needed)} required originals missing on this host", flush=True)
        return
    if not args.image_root or args.data_root is None:
        raise ValueError("Verification needs --data-root and one or more --image-root folders")
    paths = image_paths(needed, args.image_root)
    metadata = args.data_root / "meta/smapshot.parquet"
    cfg = json.loads((args.geo_out / "geo_config.json").read_text())
    if file_hash(metadata) != cfg["inputs"]["metadata_sha256"]:
        raise ValueError("Metadata differs from the V10 training run")
    positions = pd.read_parquet(metadata, columns=["id", "latitude", "longitude"]).set_index("id")
    if not positions.index.is_unique:
        raise ValueError("Duplicate coordinates for photo ID")
    positions["x"], positions["y"] = Transformer.from_crs(4326, 2056, always_xy=True).transform(
        positions.longitude, positions.latitude)
    required = np.unique(np.r_[needed, rankings["test"].id, rankings["test"].v10_id])
    if not np.isfinite(positions.loc[required, ["x", "y"]]).all(axis=None):
        raise ValueError("Missing or invalid LV95 position")
    cv2.setNumThreads(1)
    cal = all_rows(calibration, evidence(calibration, paths, out, "val", args.workers))
    selection = thresholds_for(cal, positions)
    save_json(out / "v22_selection.json", dict(visual_similarity_min=cutoff, thresholds=selection))
    # Fixed before opening the test geometry or reading its labels to score predictions.
    test = all_rows(rankings["test"], evidence(test_checked, paths, out, "test", args.workers))
    output, summary = test_results(test, selection, positions)
    atomic(out / "test_v22.csv.gz", lambda handle: output.to_csv(handle, compression="gzip", index=False))
    # Score the deployed system on every query, including those where LGV abstains.
    combined_ids = np.where(output.accepted, output.best_verified_id, output.v10_id)
    km = errors(positions, output.id, combined_ids)
    save_json(out / "test_v22_metrics.json", dict(
        test_ids_sha256=ids_hash(output.id), test_cohort=len(output),
        geometry_checked_test_queries=len(test_checked), calibration_queries=len(calibration),
        distance="Euclidean LV95 km", full_gpf_lgv=error_summary(km), **summary))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--geo-out", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--data-root", type=Path)
    parser.add_argument("--splits", type=Path, default=RELEASE / "main.csv.gz")
    parser.add_argument("--stage", choices=["plan", "verify"], default="verify")
    parser.add_argument("--image-root", action="append", type=Path)
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    if args.workers < 1:
        parser.error("--workers must be positive")
    args.out.mkdir(parents=True, exist_ok=True)
    from filelock import FileLock
    with FileLock(str(args.out / "v22.lock"), timeout=0):
        run(args)


if __name__ == "__main__":
    main()
