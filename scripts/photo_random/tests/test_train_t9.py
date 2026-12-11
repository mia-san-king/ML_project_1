import json

import numpy as np
import pandas as pd
import pytest

from scripts.photo_random import train_t9 as refit


def test_epoch_criterion_uses_selected_actual_means_and_earliest_tie(monkeypatch):
    # The earliest candidate has a precise first prediction but an extreme second miss.
    valid_ids = np.arange(1, 201)
    rows = pd.DataFrame({"id": np.arange(201), refit.t8.TARGET: [0., 1., 100.] + [6.] * 198})
    monkeypatch.setattr(refit, "validation_mask", lambda df, seed: df.id.isin(valid_ids))
    monkeypatch.setattr(refit.t8, "fit", lambda df, epochs, seed, device: (epochs, None))

    def predictable(epoch, rows, device):
        order = rows.id.to_numpy().copy()
        if epoch != 4:
            order[:2] = [1000, 1001]
        return pd.Series(order, index=rows.index)

    monkeypatch.setattr(refit.t8, "predict", predictable)
    result = refit.select_epoch(rows, device="cpu")
    assert result["epoch"] == 12
    assert result["candidates"][0]["selected"]["1%"]["mean_km"] == 50.5
    assert result["candidates"][1]["objective_km"] == 6.
    assert result["candidates"][2]["objective_km"] == 6.


def test_train_refit_can_score_only_the_frozen_winners(tmp_path, monkeypatch):
    diag = tmp_path/"diagnostics"
    bundle = tmp_path/"t5"
    diag.mkdir()
    bundle.mkdir()
    ids = np.arange(1, 261)
    roles = np.repeat(["val", "test_in"], [160, 100])
    manifest = pd.DataFrame({"id": ids, "split": roles, "source_group": ids, "block": ids % 20})
    split = tmp_path/"split.csv.gz"
    manifest.to_csv(split, index=False)
    audit = tmp_path/"availability.csv.gz"
    manifest.assign(status="shared").to_csv(audit, index=False)
    metadata = tmp_path/"meta.parquet"
    pd.DataFrame({"id": ids, "latitude": 46.5, "longitude": 6.6}).to_parquet(metadata, index=False)
    inputs = {"split_sha256": refit._sha256(split), "metadata_sha256": refit._sha256(metadata),
              "encoder_sha256": "encoder", "features_sha256": "matrix", "feature_ids_sha256": "ids"}
    receipt = {k: v for k, v in inputs.items() if k != "metadata_sha256"}
    receipt.update(t5_sha256="t5", gallery_sha256="gallery", splits={})
    rng = np.random.default_rng(5)
    coverage = {}
    for role in ("val", "test_in"):
        ix = ids[roles == role]
        rows = pd.DataFrame(rng.normal(size=(len(ix), len(refit.t8.INPUT_COLUMNS))), columns=refit.t8.INPUT_COLUMNS)
        rows = rows.assign(id=ix, T5_lat_pred=46.5 + rng.uniform(0., .15, size=len(ix)),
                           T5_lon_pred=6.6, T5_neighbor_id=42)
        path = diag/f"{role}.parquet"
        rows.to_parquet(path, index=False)
        receipt["splits"][role] = {"n": len(ix), "ids_sha256": refit._ids_hash(ix), "sha256": refit._sha256(path)}
        coverage[role] = {"ids_sha256": refit._ids_hash(ix)}
    frozen = rows[["id", *refit.WINNER]].rename(columns=refit.WINNER)
    frozen.to_parquet(bundle/"test_predictions.parquet", index=False)
    receipt["test_predictions_sha256"] = refit._sha256(bundle/"test_predictions.parquet")
    refit.write_json(diag/"receipt.json", receipt)
    refit.write_json(bundle/"summary.json", {"inputs": inputs, "artifacts_sha256": {
        "T5.pt": "t5", "t5_gallery.npz": "gallery", "test_predictions.parquet": receipt["test_predictions_sha256"]},
        "coverage": coverage})
    monkeypatch.setattr(refit, "DEFAULT_EPOCHS", (1, 2))
    original_read = refit.read_truth
    seen_reads = []

    def record_reads(path, selected_ids):
        if seen_reads:
            assert bool(list(tmp_path.glob("*/T9/T9.pt")))
        seen_reads.append(list(selected_ids))
        return original_read(path, selected_ids)

    monkeypatch.setattr(refit, "read_truth", record_reads)
    out = tmp_path/"final"
    metrics = refit.run(diag, split, audit, metadata, bundle, out)
    assert seen_reads == [list(ids[:160]), list(ids[160:])]
    assert metrics["full"]["n"] == 100
    assert [metrics["selected"][c]["n"] for c in ("1%", "5%")] == [1, 5]
    pred = pd.read_parquet(out/"test_predictions.parquet")
    pd.testing.assert_frame_equal(pred[frozen.columns], frozen)
    assert (pred[refit.T9_SCORE] >= 0).all()
    saved = json.loads((out/"summary.json").read_text())
    assert saved["development_n"] == 160
    assert saved["artifacts_sha256"]["T9.pt"] == refit._sha256(out/"T9.pt")
    with pytest.raises(ValueError, match="winner"):
        refit.check_winners(rows, frozen.assign(neighbor_id=55))
