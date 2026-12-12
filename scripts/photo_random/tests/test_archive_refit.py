import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd

from scripts.photo_random import archive_refit as archive


class ArchiveRefitTests(unittest.TestCase):
    def test_availability_and_sources_enforced(self):
        manifest = pd.DataFrame({"id": [1, 2, 3, 4, -1], "source_group": [1, 2, 3, 4, 1],
                                 "split": ["train", "val", "test_in", "test_in", "train"]})
        audit = manifest.iloc[:4][["id", "split"]].assign(status=["private", "shared", "shared", "pending"])
        metadata = manifest[["id"]].assign(view_type="terrestrial", latitude=47., longitude=8.)
        self.assertEqual(archive.cohort(manifest, audit, metadata).id.tolist(), [1, 2, 3])
        with self.assertRaisesRegex(ValueError, "source"):
            archive.cohort(manifest.assign(source_group=[1, 2, 2, 4, 1]), audit, metadata)
        with self.assertRaisesRegex(ValueError, "split labels"):
            archive.cohort(manifest, audit.assign(split="train"), metadata)

    def test_rule_refit_needs_support_and_uses_validation_only(self):
        # Real training references bracket the validation and test numbers at x=0.
        catalogue = pd.DataFrame({
            "id": np.arange(1, 202), "original_id": [f"A{i:03d}" for i in range(201)],
            "collection_id": 12, "view_type": "terrestrial", "x": 0., "y": 0.,
            "split": np.where(np.arange(201) % 2 == 0, "train", "val"),
        })
        catalogue.loc[[3, 5], "split"] = "test_in"
        # A query without a bracketing record must abstain, even if another query brackets it.
        catalogue.loc[3, "original_id"] = "A205"
        fallback = pd.DataFrame({"id": [4, 6], "pred_x": [25000., 20000.], "pred_y": 0.})
        with TemporaryDirectory() as temp:
            out = Path(temp)
            report = archive.run_catalog(catalogue, out, fallback)
            strict = report["test_in"]["validation_fitted_strict"]
            self.assertEqual(strict["among_covered"]["n"], 1)
            self.assertEqual(strict["archive_with_fallback_full"]["n_lt_25_km"], 1)
            self.assertEqual(strict["archive_with_fallback_full"]["mean_km"], 12.5)
            self.assertEqual(strict["coverage_pct"], 50.)
            rules_before = (out / "validation_fitted_rules.csv").read_bytes()
            pred_before = pd.read_parquet(out / "test_in_catalogue.parquet")
            # Poison test truth; frozen rules and every predicted coordinate stay identical.
            catalogue.loc[catalogue.split.eq("test_in"), "x"] = 200000.
            archive.run_catalog(catalogue, out, fallback)
            self.assertEqual((out / "validation_fitted_rules.csv").read_bytes(), rules_before)
            pd.testing.assert_frame_equal(pd.read_parquet(out / "test_in_catalogue.parquet"), pred_before)
            # No rule may be fitted when fewer than 30 validation examples remain.
            keep = ~catalogue.split.eq("val") | catalogue.id.lt(30)
            report = archive.run_catalog(catalogue[keep], out, fallback)
            self.assertEqual(report["test_in"]["validation_fitted_strict"]["among_covered"]["n"], 0)

    def test_station_group_completeness_and_pooling(self):
        rows = pd.DataFrame({
            "id": [1, 2, 3, 4, 5], "split": ["val", "val", "test_in", "test_in", "test_in"],
            "title": [" STATION: K ", "station: k", "STATION: K", "station: k", "Landmark"],
            "date_shot_min": "1950-02-08", "date_shot_max": "1950-02-08",
            "collection_id": 12, "view_type": "terrestrial", "x": 0., "y": 0.,
        })
        with TemporaryDirectory() as temp:
            out = Path(temp)
            paths = [out / "val.npz", out / "test.npz"]
            xy = np.array([[0., 0.], [30000., 0.]])
            def scores(path, ids):
                p = np.array([[.9, .1], [.4, .6]])[:len(ids)]
                np.savez(path, ids=ids, scores=p, candidate_xy=xy, kind="probabilities")
            scores(paths[0], [1, 2])
            scores(paths[1], [3, 4])
            report = archive.run_station(rows, out, paths, None)["test_in"]
            self.assertEqual(report["eligible_groups"], 1)
            self.assertEqual(report["methods"]["station_mean"]["among_covered"]["median_km"], 0)
            self.assertEqual(report["methods"]["individual"]["among_covered"]["median_km"], 15)
            self.assertEqual(report["methods"]["station_mean"]["abstained"], 1)
            scores(paths[1], [3])
            with self.assertRaisesRegex(ValueError, "eligible groups"):
                archive.run_station(rows, out, paths, None)

    def test_fallback_requires_complete_cohort(self):
        with TemporaryDirectory() as temp:
            f = Path(temp) / "fallback.csv.gz"
            pd.DataFrame({"id": [2], "pred_x": [0], "pred_y": [0]}).to_csv(f, index=False)
            with self.assertRaisesRegex(ValueError, "entire"):
                archive.load_fallback(f, pd.DataFrame(index=[1, 2]))


if __name__ == "__main__":
    unittest.main()
