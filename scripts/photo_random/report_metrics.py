"""Score final predictions against the frozen real-photo test set for the report."""
import argparse
import json
from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np
import pandas as pd

from models.geoclip_time.scripts.rerank_references import _ids_hash
from scripts.photo_random.train_t5 import GPS, METRIC, lv95_km


def distance_summary(km):
    return {"n": len(km), "mean_km": float(np.mean(km)), "median_km": float(np.median(km))}


def full_summary(km):
    hits = int(np.count_nonzero(km < 25.0))
    return {**distance_summary(km), "n_lt_25_km": hits, "pct_lt_25_km": 100 * hits / len(km)}


def evaluate(predictions, availability, metadata, estimated_error_column=None):
    for frame in (availability, predictions, metadata):
        if not pd.api.types.is_integer_dtype(frame.id) or frame.id.isna().any() or not frame.id.is_unique:
            raise ValueError("Each input must have unique integer photo IDs")

    usable = availability.status.isin(["shared", "private"])
    mask = availability.id.gt(0) & availability.split.eq("test_in") & usable
    ids = pd.Index(availability.loc[mask, "id"]).sort_values()
    pred = predictions.set_index("id").sort_index()
    if ids.empty or not np.array_equal(pred.index, ids):
        raise ValueError("Prediction IDs must exactly match the available real test_in cohort")

    # Choose IDs before looking at the ground truth. Scores come from inference.
    selected = {}
    if estimated_error_column is not None:
        if estimated_error_column in {"id", "lat_pred", "lon_pred", *GPS, "error_km", "T5_error_km"}:
            raise ValueError("Selection requires an inference-time estimated error in kilometres")
        scores = pred[[estimated_error_column]].reset_index()
        values = scores[estimated_error_column].to_numpy(dtype=np.float64)
        if not np.isfinite(values).all() or (values < 0).any():
            raise ValueError("Expected finite nonnegative estimated errors")
        ordered = scores.sort_values([estimated_error_column, "id"]).id
        for fraction in (0.01, 0.05):
            selected[f"{fraction:.0%}"] = ordered.head(max(1, round(len(ordered) * fraction)))

    truth = metadata.set_index("id").reindex(ids)[GPS].to_numpy(dtype=np.float64)
    guess = pred[["lat_pred", "lon_pred"]].to_numpy(dtype=np.float64)
    for coordinates in (truth, guess):
        if not np.isfinite(coordinates).all() or (np.abs(coordinates) > [90., 180.]).any():
            raise ValueError("Missing or invalid camera coordinates")
    km = lv95_km(truth, guess)
    if not np.isfinite(km).all():
        raise ValueError("Nonfinite projected distance")
    result = {"split": "test_in", "test_ids_sha256": _ids_hash(ids.to_numpy()),
              "distance": METRIC, "full": full_summary(km)}
    if selected:
        actual = pd.Series(km, index=ids)
        result["estimated_error_column"] = estimated_error_column
        result["selected"] = {label: distance_summary(actual.loc[chosen].to_numpy())
                              for label, chosen in selected.items()}
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("predictions", "availability", "metadata", "output"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--estimated-error-column", help="Optional inference-time estimate in kilometres; lower is better.")
    args = parser.parse_args()
    columns = ["id", "lat_pred", "lon_pred"]
    if args.estimated_error_column and args.estimated_error_column not in columns:
        columns.append(args.estimated_error_column)
    if args.output.resolve() in {p.resolve() for p in (args.predictions, args.availability, args.metadata)}:
        parser.error("Output must differ from all inputs")
    result = evaluate(pd.read_parquet(args.predictions, columns=columns),
                      pd.read_csv(args.availability, usecols=["id", "split", "status"]),
                      pd.read_parquet(args.metadata, columns=["id", *GPS]), args.estimated_error_column)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(mode="w", dir=args.output.parent, delete=False) as temp:
        temp.write(json.dumps(result, indent=2, allow_nan=False) + "\n")
    Path(temp.name).replace(args.output)


if __name__ == "__main__":
    main()
