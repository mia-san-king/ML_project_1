import unittest

import numpy as np
import pandas as pd

from models.t8_error.model import INPUT_COLUMNS
from scripts.photo_random.prepare_t9 import verify_test_winners, winner_features


class TestT9Diagnostics(unittest.TestCase):
    def test_shortlist_yields_official_features_without_query_truth(self):
        rows = pd.DataFrame({"id": [101, 102], "split": "val", "block": 5,
                             "date_shot_min": "1900-01-01", "date_shot_max": "1900-01-01"})
        refs = np.tile(np.arange(50), (2, 1))
        visual = np.tile(np.linspace(1., 0., 50), (2, 1))
        location = np.zeros((2, 50))
        location[1, 1] = 1.
        gallery = {"ids": np.arange(1, 51), "gps": np.column_stack([46. + np.arange(50)*.002, np.full(50, 8.)]),
                   "years": np.full(50, 1900.)}
        group = pd.Series([11, 12], index=[101, 102])
        frame = winner_features(rows, group, gallery, refs, visual, location, 1., 1.)
        assert set(INPUT_COLUMNS) <= set(frame)
        assert frame.T5_neighbor_id.tolist() == [1, 2]
        assert frame.t5_visual_rank.tolist() == [1, 2]
        assert frame.source_group.tolist() == [11, 12]
        assert frame.t5_location_cosine.tolist() == [0., 1.]
        assert not {"latitude", "longitude", "T5_error_km"}.intersection(frame.columns)
        saved = frame[["id", "T5_neighbor_id", "T5_lat_pred", "T5_lon_pred"]].copy()
        saved.columns = ["id", "neighbor_id", "lat_pred", "lon_pred"]
        verify_test_winners(frame, saved.iloc[::-1])
        saved.loc[1, "neighbor_id"] = 1
        with self.assertRaisesRegex(ValueError, "neighbor_id"):
            verify_test_winners(frame, saved)


if __name__ == "__main__":
    unittest.main()
