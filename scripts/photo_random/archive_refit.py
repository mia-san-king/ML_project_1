"""Refit v31 catalogue rules or evaluate v39 station pooling on the frozen photo-random cohort."""
import argparse
import hashlib
import json
from itertools import product
from pathlib import Path

import numpy as np
import pandas as pd
from pyproj import Transformer

from models.archive_localization.archive_localization import interpolate_catalog, pool_stations, station_keys


CAT = ["id", "collection_id", "view_type", "original_id"]
STATION = ["id", "collection_id", "view_type", "title", "date_shot_min", "date_shot_max"]
GPS = ["latitude", "longitude"]
XY = ["x", "y"]
PRED = ["pred_x", "pred_y"]
RULE = ["collection_id", "view_type", "catalog_gap", "anchor_km", "trajectory_km"]
TO_LV95 = Transformer.from_crs(4326, 2056, always_xy=True)
ROLES = ("train", "val", "test_in")


def cohort(manifest, audit, metadata):
    real = manifest.loc[manifest.id.gt(0), ["id", "split", "source_group"]]
    for rows in (real, audit, metadata):
        if not pd.api.types.is_integer_dtype(rows.id) or rows.id.isna().any() or not rows.id.is_unique:
            raise ValueError("All input photo IDs must be unique integers")
    if (set(real.split) != set(ROLES) or real.source_group.isna().any()
            or real.groupby("source_group").split.nunique().gt(1).any()):
        raise ValueError("Expected the three official roles with disjoint source groups")
    if set(real.id) != set(audit.id):
        raise ValueError("Availability IDs differ from the real manifest")
    full = real.merge(audit, on="id", suffixes=("", "_audit"), validate="one_to_one")
    if not full.split.equals(full.split_audit):
        raise ValueError("Availability split labels differ from the manifest")
    usable = full.loc[full.status.isin(["private", "shared"]), ["id", "split"]]
    if set(usable.split) != set(ROLES):
        raise ValueError("Every official role must have available real photos")
    meta = metadata.set_index("id")
    if not usable.id.isin(meta.index).all():
        raise ValueError("Missing metadata for available photos")
    rows = usable.join(meta, on="id", validate="one_to_one").sort_values("id").reset_index(drop=True)
    rows["view_type"] = rows.view_type.fillna("unknown")
    rows[XY] = project(rows.longitude, rows.latitude)
    return rows


def project(longitude, latitude):
    xy = np.column_stack(TO_LV95.transform(longitude.to_numpy(), latitude.to_numpy(), errcheck=True))
    if not np.isfinite(xy).all():
        raise ValueError("Missing or invalid camera coordinates")
    return xy


def distance(truth, prediction):
    return np.linalg.norm(np.asarray(prediction) - np.asarray(truth), axis=1) / 1000.0


def distances_for(predictions, truth):
    return distance(truth.loc[predictions.id, XY], predictions[PRED])


def metrics(errors):
    if not len(errors):
        return {"n": 0, "mean_km": None, "median_km": None, "n_lt_25_km": 0, "pct_lt_25_km": None,
                "n_le_5_km": 0, "pct_le_5_km": None}
    if not np.isfinite(errors).all():
        raise ValueError("Non-finite location errors")
    hits = int(np.count_nonzero(errors < 25))
    close = int(np.count_nonzero(errors <= 5))
    return {"n": len(errors), "mean_km": float(np.mean(errors)), "median_km": float(np.median(errors)),
            "n_lt_25_km": hits, "pct_lt_25_km": 100.0 * hits / len(errors),
            "n_le_5_km": close, "pct_le_5_km": 100.0 * close / len(errors)}


def wilson90(hits, count):
    z = 1.2815515655446004
    p = hits / count
    return (p + z*z/(2*count) - z*np.sqrt((p*(1-p) + z*z/(4*count))/count)) / (1+z*z/count)


def fit_rules(validation, val_truth):
    """v31's grid, order, 30-photo support and 90% one-sided Wilson precision bound at 5 km."""
    groups = validation.assign(hit=distances_for(validation, val_truth) <= 5)
    gap_grid, km_grid = (1, 2, 3, 5, 10, 20), (1, 2, 5, 10, 20)
    grid = [*product(gap_grid, km_grid, (None,)), *product(gap_grid, km_grid, (.25, .5, 1, 2, 5))]
    selected = []
    for (collection, view), group in groups.groupby(["collection_id", "view_type"]):
        gap, km, trajectory, hit = (group[c].to_numpy() for c in (*RULE[2:], "hit"))
        best, rule = (0, 0), None
        for g, k, t in grid:
            keep = (gap <= g) & (km <= k)
            if t is not None:
                keep &= trajectory <= t
            n, hits = int(keep.sum()), int(hit[keep].sum())
            if n >= 30 and (n, hits) > best and wilson90(hits, n) >= .90:
                best, rule = (n, hits), (collection, view, g, k, t)
        if rule is not None:
            selected.append(rule)
    return pd.DataFrame(selected, columns=RULE).astype({"trajectory_km": "float64"})


def apply_rules(rows, rules):
    if rows.empty or rules.empty:
        return rows.iloc[:0].copy()
    merged = rows.merge(rules[RULE], on=RULE[:2], suffixes=("", "_limit"), validate="many_to_one")
    keep = merged.catalog_gap.le(merged.catalog_gap_limit) & merged.anchor_km.le(merged.anchor_km_limit)
    keep &= merged.trajectory_km_limit.isna() | merged.trajectory_km.le(merged.trajectory_km_limit)
    return merged.loc[keep, rows.columns]


def load_fallback(path, truth):
    frame = pd.read_parquet(path) if path.suffix == ".parquet" else pd.read_csv(path)
    if frame.id.duplicated().any() or set(frame.id) != set(truth.index):
        raise ValueError("Fallback IDs must exactly equal the entire available real test cohort")
    if set(PRED) <= set(frame.columns):
        if not np.isfinite(frame[PRED].to_numpy()).all():
            raise ValueError("Invalid fallback LV95 coordinates")
    else:
        frame[PRED] = project(frame.lon_pred, frame.lat_pred)
    return frame[["id", *PRED]].sort_values("id").reset_index(drop=True)


def summarize(pred, truth, fallback=None):
    if pred.id.duplicated().any() or not pred.id.isin(truth.index).all():
        raise ValueError("Invalid prediction IDs for this split")
    result = {"coverage_pct": 100.0*len(pred)/len(truth), "total_available": len(truth),
              "abstained": len(truth)-len(pred), "among_covered": metrics(distances_for(pred, truth))}
    if fallback is not None:
        covered = fallback.loc[fallback.id.isin(pred.id)]
        blended = fallback.set_index("id").copy()
        blended.loc[pred.id, PRED] = pred[PRED].to_numpy()
        result["fallback_on_same_covered"] = metrics(distances_for(covered, truth))
        result["archive_with_fallback_full"] = metrics(distances_for(blended.reset_index(), truth))
    return result


def run_catalog(rows, out, fallback, legacy=False):
    anchors = rows.loc[rows.split.eq("train"), [*CAT, *XY]]
    queries = {role: rows.loc[rows.split.eq(role), CAT] for role in ROLES[1:]}
    predictions = {role: interpolate_catalog(anchors, query) for role, query in queries.items()}
    val_truth = rows.loc[rows.split.eq("val")].set_index("id")
    rules = fit_rules(predictions["val"], val_truth)
    rules.to_csv(out / "validation_fitted_rules.csv", index=False)
    policies = {"validation_fitted_strict": rules}
    if legacy:
        old = Path(__file__).resolve().parents[2] / "models/archive_localization/sequence_archive_rules.csv"
        policies["legacy_diagnostic"] = pd.read_csv(old).rename(columns={"collection": "collection_id", "view": "view_type"})
    results = {}
    for role, guesses in predictions.items():
        truth = rows.loc[rows.split.eq(role)].set_index("id")
        selected = {name: apply_rules(guesses, rule) for name, rule in policies.items()}
        guesses = guesses.copy()
        for name, pick in selected.items():
            guesses[name] = guesses.id.isin(pick.id)
        guesses[["id", *PRED, *RULE[2:], *selected.keys()]].to_parquet(out / f"{role}_catalogue.parquet", index=False)
        results[role] = {name: summarize(p, truth, fallback if role == "test_in" else None)
                         for name, p in {"any_bracket": guesses, **selected}.items()}
    return results


def run_station(rows, out, files, fallback):
    results = {}
    for role, path in zip(ROLES[1:], files):
        queries = rows.loc[rows.split.eq(role)].copy()
        truth = queries.set_index("id")
        keys = station_keys(queries)
        counts = keys.value_counts()
        eligible = queries.loc[keys.isin(counts[counts.ge(2)].index), "id"].to_numpy()
        with np.load(path, allow_pickle=False) as data:
            ids, xy = data["ids"], data["candidate_xy"]
            if (ids.ndim != 1 or ids.dtype.kind not in "iu" or not pd.Index(ids).is_unique
                    or not np.isin(ids, queries.id).all() or not np.isin(eligible, ids).all()):
                raise ValueError(f"Incomplete eligible groups or misaligned {role} station scores")
            if xy.ndim != 2 or xy.shape[1] != 2 or len(xy) == 0 or not np.isfinite(xy).all():
                raise ValueError("Expected finite N x 2 candidate positions in LV95 metres")
            kind = str(data["kind"].item())
            maps = data["scores"]
            if maps.shape != (len(ids), len(xy)):
                raise ValueError("Score axes differ from IDs/grid")
            scores = maps[pd.Index(ids).get_indexer(eligible)]
            del maps
        if kind not in ("probabilities", "logits"):
            raise ValueError("Score kind must be probabilities or logits")
        pooled = pool_stations(queries[["split", *STATION]], eligible, scores, xy,
                               "probability" if kind == "probabilities" else "score")
        pooled.drop(columns="station").to_parquet(out / f"{role}_station.parquet", index=False)
        methods = ["individual", "station_mean", "shuffled_mean"]
        if kind == "probabilities":
            methods.append("station_mean_log_probability")
        group_results = {name: summarize(pooled.loc[pooled.method.eq(name)], truth,
                                          fallback if role == "test_in" else None) for name in methods}
        results[role] = {"eligible_groups": int(counts.ge(2).sum()), "score_kind": kind, "methods": group_results}
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="action", required=True)
    catalogue = commands.add_parser("interpolate")
    catalogue.add_argument("--legacy-rules", action="store_true",
                           help="Diagnostic only: original calibration may overlap the new test set.")
    station = commands.add_parser("pool")
    station.add_argument("--val-scores", type=Path, required=True)
    station.add_argument("--test-scores", type=Path, required=True)
    for command in (catalogue, station):
        for arg in ("split-csv", "availability", "metadata", "output-dir"):
            command.add_argument("--" + arg, type=Path, required=True)
        command.add_argument("--fallback-predictions", type=Path,
                             help="Optional full test predictions. Eligible archive estimates override this baseline.")
    args = parser.parse_args()
    ids = pd.read_csv(args.split_csv, usecols=["id", "split", "source_group"])
    availability = pd.read_csv(args.availability, usecols=["id", "split", "status"])
    cols = CAT if args.action == "interpolate" else STATION
    rows = cohort(ids, availability, pd.read_parquet(args.metadata, columns=[*cols, *GPS]))
    test = rows.loc[rows.split.eq("test_in")].set_index("id")
    out = args.output_dir
    out.mkdir(parents=True, exist_ok=True)
    fallback = load_fallback(args.fallback_predictions, test) if args.fallback_predictions else None
    report = {"distance": "Euclidean distance in CH1903+ / LV95 (EPSG:2056), km",
              "counts": rows.split.value_counts().to_dict(),
              "test_ids_sha256": hashlib.sha256(test.index.to_numpy(dtype="<i8").tobytes()).hexdigest()}
    if fallback is not None:
        report["fallback_file"] = args.fallback_predictions.name
        report["fallback_full"] = metrics(distances_for(fallback, test))
    if args.action == "interpolate":
        report["selection"] = "Only validation fits v31 thresholds. Only real training photos are anchors."
        report["results"] = run_catalog(rows, out, fallback, args.legacy_rules)
    else:
        report["selection"] = "Group by exact station/date within each query split; station_mean is primary."
        report["results"] = run_station(rows, out, [args.val_scores, args.test_scores], fallback)
    name = out / f"{args.action}_report.json"
    tmp = name.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    tmp.replace(name)
    print(name, flush=True)


if __name__ == "__main__":
    main()
