import numpy as np
import pandas as pd
import pytest

from models.t8_error import model as t8
from models.t9_reliability import experiment as ex


def test_global_selection_handles_ties_and_reports_paired_hits():
    rows = pd.DataFrame({
        "id": [7, 3, 1, 2, 4, 8], "cohort": ["a", "a", "b", "b", "a", "b"],
        "T5_error_km": [5.0, 8.0, 9.0, 2.0, 3.0, 9.0],
        "T8_refit_km": [1., 0., 2., 3., 2., 4.],
        "T9_p5": [.9, .9, .9, 1., .5, 0.],
    })
    # T8 -> [3,7,1], T9 -> [2,1,3]. Three tied at .9 are broken by ID.
    out = ex.coverage_report(rows.sample(frac=1, random_state=7), 0.5)
    assert out["n_selected"] == 3
    assert out["methods"]["T8_refit_km"]["hits_5km"] == 1
    assert out["methods"]["T9_p5"]["hits_5km"] == 1
    assert out["methods"]["T9_p5"]["median_error_km"] == 8.0
    assert out["methods"]["T9_p5"]["by_cohort"]["b"] == {"n": 2, "hits_5km": 1}
    assert out["paired_T9_minus_T8_refit"] == {
        "overlap": 2, "hits_gained": 1, "hits_lost": 1, "net_hits": 0,
    }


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


def test_saved_heads_reproduce_eval_and_training_ids_are_disjoint(tmp_path):
    rows = fixture(200)
    test_rows = fixture(104, 1001)
    test_rows["role"] = "final_evaluation"
    test_rows["cohort"] = np.resize(["test_in", "test_city", "test_region"], len(test_rows))
    test_rows["T8_expected_km"] = test_rows["t5_visual_std"].abs()
    results = ex.fit_study(rows, test_rows, tmp_path/"run", epochs=(1, 2), seed=42)
    assert results["development"]["n"] == 200
    assert results["official"]["1%"]["n_selected"] == 1
    assert results["official"]["5%"]["n_selected"] == 5
    pred = pd.read_parquet(tmp_path/"run"/"predictions.parquet")
    np.testing.assert_array_equal(pred.id, test_rows.id)
    np.testing.assert_allclose(pred.T8_refit_km, t8.predict(t8.load(tmp_path/"run"/"T8.pt"), test_rows))
    reloaded = ex.load_t9(tmp_path/"run"/"T9.pt")
    np.testing.assert_allclose(pred.T9_p5, ex.probabilities(reloaded, test_rows))
    assert pred.T9_p5.between(0, 1).all()
    valid = pd.read_parquet(tmp_path/"run"/"validation.parquet")
    assert set(valid.id).isdisjoint(pred.id)
    assert results["development"]["hits_5km"] == 100


def test_one_photo_returns_the_archived_t5_winner_and_the_batch_probability(monkeypatch):
    from models.t9_reliability import predict_photo as app

    rows = fixture(16)
    query = rows.iloc[[9]]
    native = {name[3:]: float(query[name].iloc[0]) for name in t8.WINNER_COLUMNS}
    native.update({name: float(query[name].iloc[0]) for name in t8.INPUT_COLUMNS if name not in t8.WINNER_COLUMNS})
    native["neighbor_id"] = 71306
    head = ex._fit_t9(rows, epochs=1, seed=42, device="cpu")
    calls = []

    def frozen_t5(**options):
        calls.append(options)
        return native

    monkeypatch.setattr(app, "predict_t5_with_diagnostics", frozen_t5)
    result = app.predict_photo(feature="x.npy", t5_model="T5.pt", gallery="g.npz",
                               t9_head=head, date_min="1900", date_max="1910")
    assert calls == [dict(feature="x.npy", model_path="T5.pt", gallery_path="g.npz",
                          date_min="1900", date_max="1910", device="cpu")]
    assert result["neighbor_id"] == 71306
    assert result["lat_pred"] == native["lat_pred"] and result["lon_pred"] == native["lon_pred"]
    assert result["p_within_5km"] == float(ex.probabilities(head, query)[0])


def test_official_loader_rejects_an_unrecognized_prediction_table(tmp_path):
    original = tmp_path/"predictions.parquet"
    fixture(12).to_parquet(original)
    with pytest.raises(ValueError, match="official T8 archive"):
        ex.load_official(original)
