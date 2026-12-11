"""Guard the boundary between the refitted encoder, train gallery and official test."""
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
import torch
from pyproj import Transformer
from torch.nn.functional import normalize

from scripts.photo_random import train_t5 as t5


def manifest():
    return pd.DataFrame({
        "id": [5, 8, 10, 21, -5, -8],
        "parent_id": [5, 8, 10, 21, 5, 8],
        "source_group": [5, 8, 10, 21, 5, 8],
        "split": ["train", "val", "test_in", "test_in", "train", "unused_variant"],
        "is_synthetic": [0, 0, 0, 0, 1, 1],
    })


def test_check_roles_and_hashes():
    expected = {"fit_train_ids_sha256": t5._ids_hash([5]), "validation_ids_sha256": t5._ids_hash([8])}
    ids = np.array([5, -5, 8, 10])
    coverage = t5.check_cohorts(manifest(), ids, expected)
    assert coverage["test_in"] == {"expected_originals": 2, "available_originals": 1,
                                   "missing_originals": 1, "ids_sha256": t5._ids_hash([10])}
    with pytest.raises(ValueError, match="fit_train_ids_sha256"):
        t5.check_cohorts(manifest(), ids, dict(expected, fit_train_ids_sha256=t5._ids_hash([5, 10])))
    for invalid in ([5, 8, 10, -8], [-5, 8, 10], [5, 8, 10, 99]):
        with pytest.raises(ValueError):
            t5.check_cohorts(manifest(), np.array(invalid), expected)
    crossing = manifest()
    crossing.loc[crossing.id == 8, "source_group"] = 5
    with pytest.raises(ValueError, match="source"):
        t5.check_cohorts(crossing, ids, expected)


def test_lv95_three_four_five_triangle():
    inverse = Transformer.from_crs(2056, 4326, always_xy=True)
    lon, lat = inverse.transform([2600000., 2603000.], [1200000., 1204000.])
    gps = np.column_stack((lat, lon))
    np.testing.assert_allclose(t5.lv95_km(gps[:1], gps[1:]), [5.], atol=1e-6)


class TinyTower:
    embed_dim = 2
    time_dim = 3
    mode = "both"

    def encode_image(self, features, times):
        return normalize(features[:, :2], dim=-1)

    def encode_location_base(self, gps):
        return normalize(gps, dim=-1)

    def location_time_adapter(self, gps, times):
        return gps


def test_gallery_validation_selection_and_pooled_predictions(tmp_path):
    ids = np.r_[np.arange(1, 51), -1, 51, 52, 53]
    splits = ["train"] * 51 + ["val", "test_in", "test_in"]
    reference = np.zeros((len(ids), 2), dtype="float32")
    reference[:, 0] = 1
    reference[50:, :] = [0., 1.]
    frame = pd.DataFrame({"id": ids, "split": splits, "block": 0, "feat_idx": np.arange(len(ids)),
                         "latitude": 47., "longitude": 7. + np.abs(ids) / 1000.,
                         "date_shot_min": "1922-01-01", "date_shot_max": "1922-12-31"})
    data = SimpleNamespace(table=frame, features=reference, times=np.zeros((len(ids), 3)))
    result, selected = t5.fit_reranker(data, TinyTower(), TinyTower(), tmp_path, device="cpu")
    assert result.id.tolist() == [52, 53]
    assert selected["validation_ids_sha256"] == t5._ids_hash([51])
    assert selected["gamma"] == selected["weight"] == 0
    assert result.neighbor_id.tolist() == [1, 1]
    with np.load(tmp_path / "t5_gallery.npz", allow_pickle=False) as gallery:
        assert gallery["ids"].tolist() == list(range(1, 51))
        assert gallery["groups"].tolist() == [*range(50), 0]
    expected = t5.lv95_km(result[["latitude","longitude"]], result[["lat_pred","lon_pred"]])
    np.testing.assert_allclose(result.error_km, expected)


def test_training_packages_and_serves_the_same_predictions(tmp_path, monkeypatch):
    import json
    from functools import partial

    import yaml

    from models.geoclip_time.tests.test_temporal_training import tiny_factory
    from models.t5_reranker import predict_photo, rerank

    # Exercise the full trainer, checkpoint restore and indexed serving contract with small towers.
    ids = np.arange(1, 56)
    roles = ["train"] * 50 + ["val"] * 2 + ["test_in"] * 3
    for subdir in ["features", "meta", "geo", "configs"]:
        (tmp_path / subdir).mkdir()
    meta = pd.DataFrame({"id": ids, "latitude": 46. + ids / 200., "longitude": 7. + ids / 200.,
                         "date_shot_min": "1920-01-01", "date_shot_max": "1921-01-01"})
    split = tmp_path / "main.csv.gz"
    manifest = pd.DataFrame({"id": ids, "parent_id": ids, "source_group": ids,
                             "is_synthetic": 0, "split": roles, "block": 0})
    manifest.to_csv(split, index=False)
    # One unavailable official test original is retained in expected-cohort accounting.
    available_ids = ids[:-1][::-1].copy()
    X = np.random.default_rng(0).standard_normal((len(available_ids), 768)).astype(np.float32)
    features = tmp_path / "features/clip_vitl14.npy"
    feature_ids = tmp_path / "features/clip_vitl14_ids.npy"
    metadata = tmp_path / "meta/smapshot.parquet"
    encoder = tmp_path / "encoder.safetensors"
    encoder.write_bytes(b"refitted fixture")
    meta.to_parquet(metadata, index=False)
    np.save(features, X)
    np.save(feature_ids, available_ids)
    np.save(tmp_path / "geo/grid_1km.npy", meta[t5.GPS].to_numpy(np.float32))
    for name, filename in t5.CONFIGS.items():
        cfg = {"epochs": 1, "batch_size": 16, "n_neg": 2, "val_limit": 1, "allow_partial_features": True,
               "model": {"backbone": "tiny-test", "embed_dim": 4, "hidden_dim": 8,
                         "mode": "both" if name == "T1" else "none"}}
        (tmp_path / "configs" / filename).write_text(yaml.safe_dump(cfg))
    digests = {key: t5._sha256(path) for key, path in [
        ("split_sha256", split), ("encoder_sha256", encoder), ("features_sha256", features),
        ("feature_ids_sha256", feature_ids), ("metadata_sha256", metadata)]}
    digests.update(fit_train_ids_sha256=t5._ids_hash(ids[:50]), validation_ids_sha256=t5._ids_hash(ids[50:52]))
    receipt = tmp_path / "features/refit_receipt.json"
    t5.write_json(receipt, digests)
    t5.write_json(tmp_path / "summary.json", {"manifest_sha256": digests["split_sha256"]})
    monkeypatch.setattr(t5, "RELEASE", tmp_path)
    monkeypatch.setattr(t5, "CONFIG_DIR", tmp_path / "configs")
    monkeypatch.setattr(t5, "run_training", partial(t5.run_training, model_factory=tiny_factory))
    monkeypatch.setattr(t5, "load_temporal_checkpoint", partial(t5.load_temporal_checkpoint, model_factory=tiny_factory))
    monkeypatch.setattr(rerank, "build_temporal_model", tiny_factory)
    summary = t5.run(tmp_path, split, None, encoder, tmp_path / "trained", "cpu")
    result = json.loads(summary.read_text())
    assert result["coverage"]["test_in"]["missing_originals"] == 1
    assert result["test"]["n"] == 2
    predictions = pd.read_parquet(summary.parent / "test_predictions.parquet")
    assert set(predictions.id) == {53, 54}
    assert result["test"]["median_km"] == pytest.approx(np.median(predictions.error_km))
    for row in predictions.itertuples():
        query = tmp_path / f"q{row.id}.npy"
        np.save(query, X[np.flatnonzero(available_ids == row.id)[0]])
        pred = predict_photo.predict_indexed_photo(model_path=summary.parent / "T5.pt",
                 gallery_path=summary.parent / "t5_gallery.npz", feature=query,
                 date_min="1920-01-01", date_max="1921-01-01")
        assert pred["neighbor_id"] == row.neighbor_id
        assert (pred["lat_pred"], pred["lon_pred"]) == (row.lat_pred, row.lon_pred)
    encoder.write_bytes(b"other checkpoint")
    with pytest.raises(ValueError, match="encoder_sha256"):
        t5.run(tmp_path, split, None, encoder, tmp_path / "other_run", "cpu")
