import numpy as np
import pandas as pd

from run_cantons import evaluate_choices, paired_intervals, present


def test_switched_experts_compare_identical_distances_and_omit_ties():
    rows = pd.DataFrame({"block":[1, 1, 2, 2], "T4_error_km":[3., 8., 6., 13.],
                         "T5_error_km":[1., 8., 12., 9.]})
    choices = {"prior": np.array([True, True, False, False]), "new": np.array([False, False, True, True])}
    result = evaluate_choices(rows, choices, [("new", "prior")], bootstrap=True)
    diff = result["paired"]["new_vs_prior"]
    assert (diff["improved"], diff["worsened"], diff["equal_after_switch"]) == (2, 1, 1)
    assert diff["net_correct_non_ties"] == 1
    assert diff["saved_km"] == 8 and diff["added_km"] == 4
    assert result["methods"]["new"]["n_non_ties"] == 3
    assert result["methods"]["new"]["mean_oracle_regret_km"] == 1.
    assert diff["paired_block_intervals"]["blocks"] == 2


def test_uninformative_bootstrap_preserves_undefined_accuracy():
    rows = pd.DataFrame({"block":[1, 2], "T4_error_km":[1, 2], "T5_error_km":[1, 2]})
    b = paired_intervals(rows, np.array([True, True]), np.array([False, False]))
    assert b["accuracy_gain_pp_ci95"] is None
    assert b["mean_error_reduction_km_ci95"] == [0, 0]


def test_match_ids_uses_each_photo_once_in_consistent_order():
    rows = pd.DataFrame({"id": [5, 9, 2], "prediction": [8, 1, 10]})
    subset = present(rows, [9, 2])
    assert subset.id.tolist() == [2, 9] and subset.prediction.tolist() == [10, 1]
