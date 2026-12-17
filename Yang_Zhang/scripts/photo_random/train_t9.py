"""Fit a T9 error head for the frozen photo-random T5 and score its test predictions."""
import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd
import torch

from models.geoclip_time.scripts.rerank_references import _ids_hash, _sha256
from models.t8_error import model as t8
from models.t9_reliability.experiment import COVERAGES, DEFAULT_EPOCHS, T9_SCORE, select_photos, validation_mask
from scripts.photo_random.report_metrics import distance_summary, evaluate
from scripts.photo_random.train_t5 import GPS, METRIC, lv95_km, write_json


SEED = 42
WINNER = {"T5_neighbor_id": "neighbor_id", "T5_lat_pred": "lat_pred", "T5_lon_pred": "lon_pred"}


def read_diagnostics(path, role, receipt, expected_ids):
    spec = receipt["splits"][role]
    if _sha256(path) != spec["sha256"]:
        raise ValueError(f"{role} diagnostics checksum mismatch")
    rows = pd.read_parquet(path, columns=["id", "T5_neighbor_id", *t8.INPUT_COLUMNS]).sort_values("id")
    ids = rows.id.to_numpy()
    if (len(ids) != spec["n"] or _ids_hash(ids) != spec["ids_sha256"]
            or not np.array_equal(ids, expected_ids)):
        raise ValueError(f"{role} diagnostic IDs differ from the frozen cohort")
    return rows.reset_index(drop=True)


def select_epoch(development, *, device):
    held_out = validation_mask(development, seed=SEED)
    train, valid = development.loc[~held_out], development.loc[held_out]
    history = []
    for epoch in DEFAULT_EPOCHS:
        head, _ = t8.fit(train, epochs=epoch, seed=SEED, device=device)
        scored = valid[["id", t8.TARGET]].copy()
        scored[T9_SCORE] = t8.predict(head, valid, device=device)
        metrics = {}
        for fraction in COVERAGES:
            selected = select_photos(scored, fraction)
            metrics[f"{fraction:.0%}"] = distance_summary(selected[t8.TARGET].to_numpy())
        objective = float(np.mean([group["mean_km"] for group in metrics.values()]))
        history.append({"epoch": epoch, "selected": metrics, "objective_km": objective})
        print(f"T9 epoch candidate {epoch}: development objective {objective:.5f} km", flush=True)
    best = min(history, key=lambda candidate: (candidate["objective_km"], candidate["epoch"]))
    return {"epoch": best["epoch"], "candidates": history,
            "criterion": "Minimize the equally weighted mean of actual mean LV95 errors at 1% and 5% coverage "
                         "on held-out development blocks. Ties choose the earliest epoch.",
            "fit_photos": len(train), "selection_photos": len(valid),
            "fit_ids_sha256": _ids_hash(train.id), "selection_ids_sha256": _ids_hash(valid.id)}


def fit(data, *, device):
    selection = select_epoch(data, device=device)
    head, _ = t8.fit(data, epochs=selection["epoch"], seed=SEED, device=device)
    return head, selection


def read_truth(metadata, ids):
    truth = pd.read_parquet(metadata, columns=["id", *GPS], filters=[("id", "in", ids.tolist())])
    return truth.set_index("id", verify_integrity=True).loc[ids].reset_index()


def cohort_ids(availability, manifest, t5_summary, role):
    eligible = availability.id.gt(0) & availability.split.eq(role) & availability.status.isin(["shared", "private"])
    ids = np.sort(availability.loc[eligible, "id"].to_numpy())
    if (not len(ids) or _ids_hash(ids) != t5_summary["coverage"][role]["ids_sha256"]
            or not manifest.loc[ids, "split"].eq(role).all()):
        raise ValueError(f"Incorrect frozen {role} cohort")
    return ids


def check_winners(rows, frozen):
    predicted = rows.set_index("id")[list(WINNER)].rename(columns=WINNER).sort_index()
    expected = frozen.set_index("id", verify_integrity=True)[list(WINNER.values())].sort_index()
    if not expected.index.equals(predicted.index) or not np.array_equal(predicted, expected):
        raise ValueError("T9 diagnostics must reproduce every recorded T5 winner and coordinate")


def run(diagnostics, split_csv, availability, metadata, t5_dir, output, *, device="cpu"):
    if output.exists():
        raise FileExistsError(f"Use a new output directory: {output}")
    t5_summary = json.loads((t5_dir/"summary.json").read_text())
    receipt = json.loads((diagnostics/"receipt.json").read_text())
    artifacts, inputs = t5_summary["artifacts_sha256"], t5_summary["inputs"]
    source = {**{k: inputs[k] for k in ("split_sha256", "encoder_sha256", "feature_ids_sha256", "features_sha256")},
              "test_predictions_sha256": artifacts["test_predictions.parquet"],
              "t5_sha256": artifacts["T5.pt"], "gallery_sha256": artifacts["t5_gallery.npz"]}
    if (any(receipt.get(k) != v for k, v in source.items()) or _sha256(split_csv) != inputs["split_sha256"]
            or _sha256(metadata) != inputs["metadata_sha256"]):
        raise ValueError("Diagnostic provenance, split or metadata differs from the frozen T5")

    audit = pd.read_csv(availability, usecols=["id", "split", "status"])
    manifest = pd.read_csv(split_csv, usecols=["id", "split", "source_group", "block"]).set_index("id", verify_integrity=True)
    assignments = manifest.loc[manifest.index > 0]
    if (not audit.id.is_unique or assignments.source_group.isna().any()
            or assignments.groupby("source_group").split.nunique().gt(1).any()):
        raise ValueError("Invalid availability or source groups cross split boundaries")
    val_ids = cohort_ids(audit, manifest, t5_summary, "val")
    val = read_diagnostics(diagnostics/"val.parquet", "val", receipt, val_ids)
    val[["block", "source_group"]] = manifest.loc[val_ids, ["block", "source_group"]].to_numpy()
    val[t8.TARGET] = lv95_km(read_truth(metadata, val_ids)[GPS], val[["T5_lat_pred", "T5_lon_pred"]])
    print(f"Fitting T9 on {len(val)} real validation photos using {device}", flush=True)
    torch.set_num_threads(2)
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output.parent) as temp:
        stage = Path(temp)/"T9"
        stage.mkdir()
        head, selection = fit(val, device=device)
        t8.save(head, stage/"T9.pt")

        # Head weights and all choices are fixed before test inference or scoring.
        head = t8.load(stage/"T9.pt", device=device)
        test_ids = cohort_ids(audit, manifest, t5_summary, "test_in")
        test = read_diagnostics(diagnostics/"test_in.parquet", "test_in", receipt, test_ids)
        estimates = t8.predict(head, test, device=device)
        frozen_path = t5_dir/"test_predictions.parquet"
        if _sha256(frozen_path) != source["test_predictions_sha256"]:
            raise ValueError("Frozen T5 prediction file checksum mismatch")
        check_winners(test, pd.read_parquet(frozen_path, columns=["id", *WINNER.values()]))
        predictions = test[["id", *WINNER]].rename(columns=WINNER).copy()
        predictions[T9_SCORE] = estimates
        predictions.to_parquet(stage/"test_predictions.parquet", index=False)
        metrics = evaluate(predictions, audit, read_truth(metadata, test_ids), T9_SCORE)
        write_json(stage/"report_metrics.json", metrics)
        write_json(stage/"summary.json", {
            "model": "T9", "seed": SEED, "development_n": len(val), "development_ids_sha256": _ids_hash(val_ids),
            "development": "The frozen CLIP and T5 used the training split to fit their parameters. "
                           "Validation photos were previously used for base-model selection and T5 reranker tuning. "
                           "The T9 head fits validation errors; its epoch selection splits these photos by geographic "
                           "blocks while keeping source families together. The final head refits on all validation rows.",
            "target": METRIC, "feature_columns": list(t8.INPUT_COLUMNS), "hidden": list(t8.HIDDEN),
            "selection": selection, "inputs": {**source, "diagnostics_receipt_sha256": _sha256(diagnostics/"receipt.json"),
                                               "metadata_sha256": inputs["metadata_sha256"],
                                               "availability_sha256": _sha256(availability)},
            "artifacts_sha256": {f.name: _sha256(f) for f in sorted(stage.iterdir())},
        })
        stage.rename(output)
    return metrics


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("diagnostics", "split-csv", "availability", "metadata", "t5-dir", "output"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    print(json.dumps(run(**vars(parser.parse_args())), indent=2), flush=True)


if __name__ == "__main__":
    main()
