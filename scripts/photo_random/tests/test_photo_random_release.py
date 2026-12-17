"""The two random cohorts use different encoders with one shared split assignment."""
import json
import unittest

from scripts.photo_random import run_geo_prior as geo


class PublishedCohorts(unittest.TestCase):
    def test_release_tracks_the_encoder_and_test_ids(self):
        current = geo.ROOT / "results/photo_random_v2/t5_reranker"
        receipt = json.loads((current / "refit_receipt.json").read_text())
        assigned, scores = geo.release_for_encoder(receipt["encoder_sha256"])
        self.assertEqual(scores, current)
        release = json.loads((assigned / "summary.json").read_text())
        roles = release["counts"]["roles"]
        self.assertEqual(receipt["split_sha256"], release["source_manifest_sha256"])
        self.assertEqual(roles["train"]["ids_sha256"], receipt["fit_train_ids_sha256"])
        self.assertEqual(roles["val"]["ids_sha256"], receipt["validation_ids_sha256"])
        metrics = json.loads((scores / "report_metrics.json").read_text())
        self.assertEqual(roles["test_in"]["ids_sha256"], metrics["test_ids_sha256"])
        self.assertEqual(metrics["full"]["n"], 56674)

    def test_legacy_and_unknown_encoders(self):
        checks = (geo.T5_RESULTS / "SHA256SUMS").read_text().splitlines()
        sha = next(x.split()[0] for x in checks if x.endswith("encoder/model.safetensors"))
        self.assertEqual(geo.release_for_encoder(sha), (geo.RELEASE, geo.T5_RESULTS))
        with self.assertRaises(ValueError):
            geo.release_for_encoder("0" * 64)
