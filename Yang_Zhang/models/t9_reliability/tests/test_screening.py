import numpy as np
import pandas as pd
import pytest

from models.t8_error import model as t8
from models.t9_reliability import experiment as ex


def test_global_selection_ranks_low_expected_km_and_breaks_ties_by_id():
    rows = pd.DataFrame({
        "id": [7, 3, 1, 2, 4, 8], "cohort": ["a", "a", "b", "b", "a", "b"],
        "T5_error_km": [5., 8., 9., 2., 3., 9.],
        "T9_expected_km": [1., 0., 2., 3., 2., 4.],
    }).sample(frac=1, random_state=7)
    # Lowest scores select IDs 3, 7 and 1, with 1 beating 4 on a tie.
    assert ex.select_photos(rows.drop(columns=["T5_error_km"]), .5).id.tolist() == [3, 7, 1]
    out = ex.coverage_report(rows, 0.5)
    assert out["n_selected"] == 3
    assert out["hits_5km"] == 1
    assert out["median_error_km"] == 8.
    assert out["by_cohort"]["b"] == {"n": 1, "hits_5km": 0}


def test_block_assignment_respects_source_groups_and_is_stable():
    rows = pd.DataFrame({"id": np.arange(30), "block": np.arange(30) // 2,
                         "source_group": np.arange(30)})
    rows.loc[1:2, "source_group"] = 100
    first = ex.validation_mask(rows)
    second = ex.validation_mask(rows.sample(frac=1, random_state=5)).sort_index()
    pd.testing.assert_series_equal(first, second)
    assert set(rows.loc[first, "block"]).isdisjoint(rows.loc[~first, "block"])
    assert set(rows.loc[first, "source_group"]).isdisjoint(rows.loc[~first, "source_group"])
    assert 0 < first.sum() < len(rows)


def fixture(n, start=1):
    rng = np.random.default_rng(12)
    rows = pd.DataFrame(rng.normal(size=(n, len(t8.INPUT_COLUMNS))), columns=t8.INPUT_COLUMNS)
    rows["id"] = np.arange(start, start + n)
    rows["block"] = np.arange(n) // 8
    rows["T5_error_km"] = np.resize([1., 5., 6., 30.], n)
    return rows


def test_official_overlap_and_invalid_targets_are_rejected():
    dev = fixture(100)
    off = fixture(40, 100)
    with pytest.raises(ValueError, match="overlap"):
        ex.validate_data(dev, off)
    off["id"] += 100
    dev.loc[0, "T5_error_km"] = -1
    with pytest.raises(ValueError, match="nonnegative"):
        ex.validate_data(dev, off)


def test_fitted_and_reused_checkpoint_match_frozen_t5_and_order(tmp_path):
    development = fixture(200)
    official = fixture(104, 1001)
    official["cohort"] = np.resize(["test_in", "test_city", "test_region"], len(official))
    official["T5_neighbor_id"] = official.id + 1_000
    fitted = tmp_path/"fitted"
    score_only = tmp_path/"replay"
    summary = ex.fit_study(development, official, fitted, epochs=(1, 2), seed=42)
    assert summary["development"]["n"] == 200
    assert summary["selection"]["epoch"] in (1, 2)
    assert summary["official"]["1%"]["n_selected"] == 1
    assert summary["official"]["5%"]["n_selected"] == 5
    assert summary["full_coverage"]["n"] == len(official)
    assert (fitted/"T9.pt").is_file()
    predictions = pd.read_parquet(fitted/"predictions.parquet")
    frozen = ["id", "T5_neighbor_id", "T5_lat_pred", "T5_lon_pred", "T5_error_km"]
    pd.testing.assert_frame_equal(predictions[frozen], official[frozen])
    np.testing.assert_allclose(predictions.T9_expected_km, t8.predict(t8.load(fitted/"T9.pt"), official))
    assert (predictions.T9_expected_km >= 0).all()
    valid = pd.read_parquet(fitted/"validation.parquet")
    assert set(valid.id).isdisjoint(predictions.id)
    replay = ex.evaluate_checkpoint(fitted/"T9.pt", official, score_only)
    assert replay["official"] == summary["official"]
    assert (fitted/"T9.pt").read_bytes() == (score_only/"T9.pt").read_bytes()
    pd.testing.assert_frame_equal(predictions, pd.read_parquet(score_only/"predictions.parquet"))


def test_one_photo_returns_t5_winner_and_same_estimated_km_as_batch(monkeypatch, tmp_path):
    from models.t8_error import predict_photo as t8_app
    from models.t9_reliability import predict_photo as app

    rows = fixture(16)
    query = rows.iloc[[9]]
    native = {name[3:]: float(query[name].iloc[0]) for name in t8.WINNER_COLUMNS}
    native.update({name: float(query[name].iloc[0]) for name in t8.INPUT_COLUMNS if name not in t8.WINNER_COLUMNS})
    native["neighbor_id"] = 71306
    model_path = tmp_path/"T9.pt"
    head, _ = t8.fit(rows, epochs=1)
    t8.save(head, model_path)
    calls = []

    def frozen_t5(**options):
        calls.append(options)
        return native

    monkeypatch.setattr(t8_app, "predict_t5_with_diagnostics", frozen_t5)
    result = app.predict_photo(feature="x.npy", t5_model="T5.pt", gallery="g.npz",
                               t9_model=model_path, date_min="1900", date_max="1910")
    assert calls == [dict(feature="x.npy", model_path="T5.pt", gallery_path="g.npz",
                          date_min="1900", date_max="1910", device="cpu")]
    assert result == {"neighbor_id": 71306, "lat_pred": native["lat_pred"], "lon_pred": native["lon_pred"],
                      "expected_error_km": float(t8.predict(head, query).iloc[0])}


def test_classifier_checkpoint_rejected_before_use(tmp_path):
    import torch
    wrong = tmp_path/"old.pt"
    torch.save({"model": "T9", "format_version": 1, "radius_km": 5.}, wrong)
    with pytest.raises(ValueError, match="Incompatible T8 checkpoint"):
        ex.evaluate_checkpoint(wrong, fixture(20), tmp_path/"uncreated")
    assert not (tmp_path/"uncreated").exists()


def test_official_loader_rejects_an_unrecognized_prediction_table(tmp_path):
    original = tmp_path/"predictions.parquet"
    fixture(12).to_parquet(original)
    with pytest.raises(ValueError, match="official T8 archive"):
        ex.load_official(original)
