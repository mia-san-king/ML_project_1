import numpy as np
import pandas as pd
import pytest

from scripts.photo_random import report_metrics as metrics


def cohort():
    ids = np.arange(1, 101)
    audit = pd.DataFrame({"id": ids, "split": "test_in", "status": "shared"})
    extras = pd.DataFrame({"id": [101, 102, -9], "split": ["train", "test_in", "test_in"],
                           "status": ["shared", "pending", "shared"]})
    audit = pd.concat([audit, extras], ignore_index=True)
    truth = pd.DataFrame({"id": ids, "latitude": 46.5, "longitude": 6.6})
    predictions = pd.DataFrame({"id": ids, "lat_pred": 46.5, "lon_pred": 6.6,
                                "estimate": 10., "error_km": 0.})
    predictions.loc[:4, "lat_pred"] = 47.
    return predictions.iloc[::-1], audit, truth


def test_less_than_25_excludes_exact_threshold():
    d = np.array([0., 25., 50., 20.])
    assert metrics.full_summary(d) == {"n": 4, "mean_km": 23.75, "median_km": 22.5,
                                       "n_lt_25_km": 2, "pct_lt_25_km": 50.}


def test_ranking_uses_estimate_and_id_then_scores_recorded_truth():
    pred, audit, truth = cohort()
    scored = metrics.evaluate(pred, audit, truth, "estimate")
    assert scored["full"]["n_lt_25_km"] == 95
    assert scored["full"]["median_km"] == 0.
    for label, count in [("1%", 1), ("5%", 5)]:
        selected = scored["selected"][label]
        assert selected["n"] == count
        assert selected["mean_km"] == pytest.approx(selected["median_km"])
        assert selected["mean_km"] > 50
    assert "selected" not in metrics.evaluate(pred, audit, truth)


@pytest.mark.parametrize("change", ["missing", "extra", "duplicate"])
def test_exact_real_usable_test_ids_required(change):
    pred, audit, truth = cohort()
    if change == "missing":
        pred = pred.iloc[1:]
    elif change == "extra":
        pred = pd.concat([pred, pred.iloc[:1].assign(id=102)])
    else:
        pred = pd.concat([pred, pred.iloc[:1]])
    with pytest.raises(ValueError):
        metrics.evaluate(pred, audit, truth)


def test_rejects_actual_errors_as_ranking_scores():
    pred, audit, truth = cohort()
    with pytest.raises(ValueError, match="inference"):
        metrics.evaluate(pred, audit, truth, "error_km")
