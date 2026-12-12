"""Regression checks for the photo-random V10/V22 deployment."""
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from PIL import Image

from models.geo_prior_fusion.geo_prior_matching import rank_references
from scripts.photo_random import run_geo_prior as geo
from scripts.photo_random import run_geo_verifier as v22


class GeoRefitTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)

    def test_new_bank_matches_published_visual_and_prior_rankers(self):
        rng = np.random.default_rng(42)
        grid = pd.read_csv(geo.HERE / "swiss_v7_grid.csv").to_numpy(float)
        self.assertEqual(geo.ids_hash(grid), geo.GRID_HASH)
        grid = grid[[0, 3, 6, 16, 70, 122, 133, 155]]
        train = pd.DataFrame(grid[:6], columns=["x", "y"])
        train["id"] = np.arange(1, 7)
        train["feature_row"] = np.arange(6)
        features = rng.normal(size=(9, 768)).astype("float32")
        query = torch.from_numpy(features[-3:])
        probabilities = torch.tensor(rng.dirichlet(np.ones(8), 3), dtype=torch.float32)
        bank = geo.ReferenceBank(train, features, grid, "cpu")
        with torch.inference_mode():
            signals, winners, visual, sim = bank.rank(query, probabilities)
            for j, weight in enumerate(geo.LAMBDAS):
                original = rank_references(np.arange(7, 10), query.numpy(), train.id.to_numpy(),
                    features[:6], bank.xy, grid, probabilities.numpy(), policy=dict(kind="constant", weight=weight))
                np.testing.assert_array_equal(original.v10_id, bank.id[winners[:, j]])
                np.testing.assert_array_equal(original[["v2_1", "v2_2", "v2_3"]], bank.id[visual])
            for signal in range(3):
                rule = dict(kind="stump", signal_index=signal, threshold=float(np.median(signals[:, signal])),
                            low_weight=0., high_weight=16.)
                assignments = np.searchsorted(geo.LAMBDAS, geo.weights_for(rule, signals))
                np.testing.assert_array_equal(bank.rank(query, probabilities, rule)[1][:, 0],
                                              winners[np.arange(len(query)), assignments])

    def test_end_to_end_train_resume_rank_and_station_export(self):
        rng = np.random.default_rng(19)
        grid = np.array([[2602500.+5000*i, 1202500.+5000*j] for j in range(3) for i in range(4)])
        photo_xy = grid[rng.integers(len(grid), size=96)] + rng.normal(size=(96, 2))
        rows = pd.DataFrame(photo_xy, columns=["x", "y"])
        rows["id"] = np.arange(1, 97)
        rows["feature_row"] = np.arange(96)
        rows["split"] = ["train"] * 48 + ["val"] * 32 + ["test_in"] * 16
        rows["latitude"], rows["longitude"] = 46., 7.
        cache = rng.normal(size=(96, 768)).astype(np.float16)
        train = rows[rows.split.eq("train")].reset_index(drop=True)
        val = rows[rows.split.eq("val")]
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp)
            model = geo.train_grid(rows, cache, grid, out, "cpu", 1, "test")
            recovered = geo.train_grid(rows, cache, grid, out, "cpu", 1, "test")
            for a, b in zip(model.parameters(), recovered.parameters()):
                self.assertTrue(torch.equal(a, b))
            bank = geo.ReferenceBank(train, cache, grid, "cpu")
            output = geo.rank_split(recovered, val, cache, bank, out, "val", 7)
            distances = np.linalg.norm(bank.xy[output[1]] - val[["x","y"]].to_numpy()[:,None,:], axis=2)/1000
            selection = geo.fit_policy(val.id, output[0], distances, min_leaf=3)
            ranking = geo.make_ranking(val, train, output, selection["deployed"])
            self.assertTrue(ranking.v10_id.isin(train.id).all())
            np.testing.assert_array_equal(ranking.id, val.id)
            with np.load(out / "val_station_scores.npz", allow_pickle=False) as data:
                np.testing.assert_array_equal(data["ids"], val.id)
                np.testing.assert_array_equal(data["candidate_xy"], grid)
                np.testing.assert_allclose(data["scores"].sum(1), 1., atol=1e-6)
                self.assertEqual(str(data["kind"]), "probabilities")

    def test_validation_only_policy_needs_control_gain(self):
        ids = np.arange(1, 600)
        tune = geo.validation_partition(ids)
        x = np.zeros((len(ids), 3))
        x[:, 0] = np.arange(len(ids)) % 2
        km = np.ones((len(ids), len(geo.LAMBDAS))) * 15
        km[:, 3] = 2
        km[x[:,0] == 0, 0] = 1
        km[x[:,0] == 1, 0] = 50
        km[x[:,0] == 0, -1] = 50
        km[x[:,0] == 1, -1] = 1
        km[~tune, :] = 30
        expected = geo.fit_policy(ids, x, km, min_leaf=20)
        self.assertEqual(expected["candidate"]["kind"], "stump")
        self.assertEqual(expected["deployed"]["kind"], "constant")

    def test_verification_uses_pixels_and_counts_abstentions(self):
        rng = np.random.default_rng(222)
        ids = [1, 2, 3, 4, 5, 6]
        pos = pd.DataFrame({"x": np.arange(6)*1000., "y": 0., "latitude": 46., "longitude": 7.}, index=ids)
        rankings = pd.DataFrame({"id":[4, 5, 6], "v10_id":[1, 2, 2], "v2_1":[2, 3, 3], "v2_2":[3, 1, 1],
                                 "v2_3":[1, 2, 2], "similarity":[.9, .7, .5]})
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            with self.assertRaises(FileNotFoundError):
                v22.image_paths(ids, [root])
            folder = root / "0000"
            folder.mkdir()
            shared = rng.integers(0, 256, (256, 256), dtype=np.uint8)
            for i in ids:
                Image.fromarray(shared if i in [1, 4] else rng.integers(0,256,(256,256),dtype=np.uint8)).save(folder / f"{i}.jpg")
            (folder / "1.jpg").rename(root / "1.jpg")
            self.assertEqual(v22.locate_images([1, 2, 8], [root])[1], [8])
            paths = v22.image_paths(ids, [root])
            checked = v22.evidence(rankings.iloc[:1], paths, root, "val", 1)
            self.assertGreater(checked.iloc[0].best_verified_score, 0)
            all_rows = v22.all_rows(rankings, checked)
            self.assertTrue((all_rows.best_verified_score.iloc[1:] == 0).all())
            empty = v22.thresholds_for(all_rows, pos)
            self.assertIsNone(empty["best_verified/5km/0.90"])
            empty["best_verified/5km/0.90"] = 1e-6
            written, report = v22.test_results(all_rows, empty, pos)
            chosen = report["operating_points"]["best_verified/5km/0.90"]
            self.assertEqual(chosen["test_denominator"], 3)
            self.assertEqual(chosen["accepted"], 1)
            self.assertTrue(written.lat_pred.iloc[1:].isna().all())
            self.assertIsNone(v22.choose_threshold([1., .5, .5], [True, True, False], 1., minimum=2))

    def test_plan_uses_validation_gate_and_label_free_candidates(self):
        frame = pd.DataFrame({"id":np.arange(12), "v10_id":444, "v2_1":445, "v2_2":446, "v2_3":447,
                              "similarity":np.arange(12)/12})
        test = frame.assign(id=frame.id+100, similarity=[.01]*11 + [.99])
        cut, cal, checked, ids = v22.plan({"val":frame, "test":test})
        self.assertEqual(cut, frame.similarity.quantile(.8))
        self.assertEqual(list(checked.id), [111])
        self.assertNotIn(100, ids)
        self.assertEqual(set(ids), set(cal.id) | {111,444,445,446,447})


if __name__ == "__main__":
    unittest.main()
