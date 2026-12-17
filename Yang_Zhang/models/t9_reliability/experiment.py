"""Train or evaluate T9: frozen T5 locations ranked by a refitted T8 error head."""
import argparse
import hashlib
import json
from pathlib import Path
import shutil
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd

from models.t8_error import model as t8
from models.t8_error.experiment import OFFICIAL_COUNTS, sha

T9_SCORE = "T9_expected_km"
RADIUS_KM = 5.
COVERAGES = (.01, .05)
DEFAULT_EPOCHS = (4, 12, 30)
ARCHIVED_T8_PREDICTIONS = "da3b6e3e63948124da9c6bf09ec80eca732b026582c54592c59b16346f35604d"


def validate_data(development, official):
    for frame in (development, official):
        if frame.empty or not frame.id.is_unique or frame.id.isna().any() or frame.id.le(0).any():
            raise ValueError("Expected unique positive query IDs")
        t8._features(frame)
        t8._targets(frame)
    if development.id.isin(official.id).any():
        raise ValueError("Development and official query IDs overlap")
    if "cohort" in development and development.cohort.isin(OFFICIAL_COUNTS).any():
        raise ValueError("Development contains an official cohort")
    if "source_group" in development and "source_group" in official:
        if development.source_group.isin(official.source_group.dropna()).any():
            raise ValueError("Development and official source groups overlap")
    if development[t8.TARGET].le(RADIUS_KM).nunique() != 2:
        raise ValueError("Development must include both 5 km hits and misses")


def validation_mask(frame, seed=42):
    """Hold out whole spatial blocks and keep blocks sharing source families together."""
    if frame.block.isna().any():
        raise ValueError("Missing geographic block")
    blocks = frame.block.astype(str)
    parent = {value: value for value in blocks.unique()}

    def representative(value):
        while value != parent[value]:
            parent[value] = parent[parent[value]]
            value = parent[value]
        return value

    if "source_group" in frame:
        if frame.source_group.isna().any():
            raise ValueError("Missing source family")
        pairs = pd.DataFrame({"source": frame.source_group, "block": blocks}).drop_duplicates()
        duplicates = pairs.loc[pairs.source.duplicated(keep=False)]
        for _, group in duplicates.groupby("source", sort=False):
            roots = sorted({representative(block) for block in group.block})
            for root in roots[1:]:
                parent[root] = roots[0]

    components = blocks.map(representative)
    groups = sorted(components.unique())
    if len(groups) < 2:
        raise ValueError("Geographic validation requires disjoint groups")
    size = max(1, round(.2 * len(groups)))
    chosen = np.random.default_rng(seed).choice(groups, size=size, replace=False)
    return components.isin(chosen)


def select_photos(rows, fraction):
    """Select by ascending expected error, with stable ID tie-breaking and no truth input."""
    if rows.empty or not 0 < fraction <= 1:
        raise ValueError("Expected a nonempty table and a coverage fraction in (0, 1]")
    if rows.id.isna().any() or not rows.id.is_unique:
        raise ValueError("Photo IDs must be unique and nonmissing")
    scores = rows[T9_SCORE].to_numpy(dtype=np.float64)
    if not np.isfinite(scores).all() or (scores < 0).any():
        raise ValueError("Expected finite nonnegative estimated errors in kilometres")
    return rows.sort_values([T9_SCORE, "id"]).head(max(1, round(len(rows) * fraction)))


def coverage_report(rows, fraction):
    selected = select_photos(rows, fraction)
    hits = selected[t8.TARGET].le(RADIUS_KM)
    return {
        "n_population": len(rows), "n_selected": len(selected),
        "hits_5km": int(hits.sum()), "precision_5km": float(hits.mean()),
        "median_error_km": float(selected[t8.TARGET].median()),
        "by_cohort": {str(cohort): {"n": len(group), "hits_5km": int(group[t8.TARGET].le(RADIUS_KM).sum())}
                      for cohort, group in selected.groupby("cohort", sort=True)},
    }


def _select(train, validation, epochs, seed, device):
    """Select training duration by mean validation precision at both fixed coverages."""
    history, best_score = [], -1.
    for epoch in epochs:
        head, _ = t8.fit(train, epochs=epoch, seed=seed, device=device)
        estimates = t8.predict(head, validation, device=device)
        ranked = validation.assign(**{T9_SCORE: estimates})
        precisions = [float(select_photos(ranked, f)[t8.TARGET].le(RADIUS_KM).mean()) for f in COVERAGES]
        score = float(np.mean(precisions))
        history.append({"epoch": epoch, "precision_at_1pct": precisions[0], "precision_at_5pct": precisions[1]})
        if score > best_score:
            best_epoch, best_estimates, best_score = epoch, estimates, score
    return best_epoch, best_estimates, history


def _counts(rows):
    ordered = np.sort(rows.id.to_numpy(dtype="<i8"))
    return {"n": len(rows), "hits_5km": int(rows[t8.TARGET].le(RADIUS_KM).sum()),
            "ids_sha256": hashlib.sha256(ordered.tobytes()).hexdigest()}


def _reports(rows):
    return {f"{fraction:.0%}": coverage_report(rows, fraction) for fraction in COVERAGES}


def _write_evaluation(head, official, output, device, result, *, checkpoint=None, validation=None):
    if output.exists():
        raise FileExistsError(f"Use a new output directory: {output}")
    t8._targets(official)
    columns = ["id", "cohort", t8.TARGET, "T5_neighbor_id", "T5_lat_pred", "T5_lon_pred"]
    predictions = official.loc[:, columns].copy()
    predictions[T9_SCORE] = t8.predict(head, official, device=device)
    errors = predictions[t8.TARGET]
    result.update(model="T9", protocol="T5 coordinates screened by the refitted T8 expected error in kilometres. "
                  "Rank by ascending expected error and then by increasing photo ID.",
                  feature_columns=list(t8.INPUT_COLUMNS), official=_reports(predictions),
                  official_by_cohort={str(k): _counts(v) for k, v in predictions.groupby("cohort")},
                  full_coverage={"n": len(errors), "hits_5km": int(errors.le(RADIUS_KM).sum()),
                                 "precision_5km": float(errors.le(RADIUS_KM).mean()),
                                 "median_error_km": float(errors.median())})
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output.parent) as temp:
        stage = Path(temp)/"results"
        stage.mkdir()
        if checkpoint is None:
            t8.save(head, stage/"T9.pt")
        else:
            shutil.copyfile(checkpoint, stage/"T9.pt")
        predictions.to_parquet(stage/"predictions.parquet", index=False)
        if validation is not None:
            validation.to_parquet(stage/"validation.parquet", index=False)
        result["files"] = {p.name: sha(p) for p in sorted(stage.iterdir())}
        (stage/"summary.json").write_text(json.dumps(result, indent=2, allow_nan=False)+"\n", encoding="utf-8")
        stage.rename(output)
    return result


def evaluate_checkpoint(checkpoint, official, output, *, device="cpu", sources=None):
    """Replay the supplied T8-format regression head, preserving the fitted weights byte for byte."""
    head = t8.load(checkpoint, device=device)
    inputs = {**(sources or {}), "refitted_t8_sha256": sha(checkpoint)}
    return _write_evaluation(head, official, Path(output), device, {"inputs": inputs}, checkpoint=checkpoint)


def fit_study(development, official, output, *, epochs=DEFAULT_EPOCHS, seed=42, device="cpu", sources=None):
    validate_data(development, official)
    if not epochs or tuple(sorted(set(epochs))) != tuple(epochs) or epochs[0] < 1:
        raise ValueError("Expected strictly increasing positive epoch checkpoints")
    output = Path(output)
    if output.exists():
        raise FileExistsError(f"Use a new output directory: {output}")
    development = development.sort_values("id").reset_index(drop=True)
    mask = validation_mask(development, seed)
    train, validation = development.loc[~mask], development.loc[mask]
    for part in (train, validation):
        if part[t8.TARGET].le(RADIUS_KM).nunique() != 2:
            raise ValueError("Each side of the grouped development split needs both hits and misses")
    epoch, estimates, history = _select(train, validation, epochs, seed, device)
    valid = validation[["id", "block", t8.TARGET]].copy().assign(cohort="development_validation")
    valid[T9_SCORE] = estimates
    head, _ = t8.fit(development, epochs=epoch, seed=seed, device=device)
    result = {
        "inputs": sources or {}, "seed": seed,
        "criterion": "Mean validation precision at 1% and 5% coverage. Ties choose the earliest epoch. "
                     "Refit on all development photos using squared error in kilometres.",
        "development": _counts(development), "selection_training": _counts(train),
        "selection_validation": _counts(validation), "validation_blocks": sorted(validation.block.astype(str).unique()),
        "selection": {"epoch": epoch, "candidates": history}, "validation": _reports(valid),
    }
    return _write_evaluation(head, official, output, device, result, validation=valid)


def load_official(path):
    """Pin the same table of historical T5 winners, distances and original T8 estimates."""
    if sha(path) != ARCHIVED_T8_PREDICTIONS:
        raise ValueError("Expected the verified 2026-12-09 official T8 archive")
    archived = pd.read_parquet(path)
    official = archived.loc[archived.role.eq("final_evaluation") & archived.cohort.isin(OFFICIAL_COUNTS)]
    if official.cohort.value_counts().to_dict() != OFFICIAL_COUNTS:
        raise ValueError("Unexpected official T5 cohort counts")
    return official


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--development", type=Path, help="Fit the regression head on covered-region examples")
    mode.add_argument("--checkpoint", type=Path, help="Evaluate an already-refitted T8 error head")
    parser.add_argument("--official", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--epochs", type=int, nargs="+", default=DEFAULT_EPOCHS)
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args()
    official = load_official(args.official)
    sources = {"official_file_sha256": sha(args.official), "experiment_sha256": sha(Path(__file__)),
               "t8_model_sha256": sha(Path(t8.__file__))}
    if args.checkpoint:
        summary = evaluate_checkpoint(args.checkpoint, official, args.output, device=args.device, sources=sources)
    else:
        sources["development_sha256"] = sha(args.development)
        summary = fit_study(pd.read_parquet(args.development), official, args.output,
                            epochs=args.epochs, device=args.device, sources=sources)
    for label, row in summary["official"].items():
        print(f"{label}: {row['hits_5km']} / {row['n_selected']} within 5 km", flush=True)


if __name__ == "__main__":
    main()
