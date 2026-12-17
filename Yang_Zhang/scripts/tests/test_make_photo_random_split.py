import json
from hashlib import sha256
from pathlib import Path
import subprocess
import sys

import numpy as np
import pandas as pd
import pytest


REPO = Path(__file__).resolve().parents[2]


@pytest.fixture
def inputs(tmp_path):
    ids = np.arange(1, 63, dtype=np.int64)
    roles = ["buffer", "test_city", "test_region", "train", "val", "test_in"] * 10
    canonical = pd.DataFrame({
        "id": ids, "split": roles + ["outside", "nadir_train"], "block": ids % 3,
    })
    canonical.to_csv(tmp_path / "canonical.csv", index=False)
    originals = pd.DataFrame({
        "id": ids, "parent_id": pd.NA, "original_id": [f"archive-{i}" for i in ids],
        "is_synthetic": False, "is_diffusion": False, "collection_id": 1, "owner_id": 1,
        "image_url": [f"https://archive.example/{i}.jpg" for i in ids],
        "latitude": 46.5, "longitude": 7.0, "view_type": "terrestrial",
    }).set_index("id", drop=False)
    originals.loc[3, "original_id"] = originals.loc[2, "original_id"]
    originals.loc[8, "image_url"] = "https://archive.example/iiif/asset/full/200,/0/default.jpg"
    originals.loc[9, "image_url"] = "https://archive.example/iiif/asset/full/512,/0/default.jpg"
    variants = originals.assign(id=-ids, parent_id=ids, is_synthetic=True, is_diffusion=True)
    meta = pd.concat([originals, variants], ignore_index=True)
    meta.to_parquet(tmp_path / "metadata.parquet", index=False)
    # The old cache has no data for photo 1 (formerly in the buffer).
    cached = meta.id[~meta.id.abs().isin([1, 61, 62])].to_numpy()
    vectors = np.eye(len(cached), dtype=np.float32)
    left, right = (int(np.flatnonzero(cached == i)[0]) for i in (4, 5))
    vectors[right] = vectors[left]
    vectors[right, right] = 0.01
    np.save(tmp_path / "ids.npy", cached)
    np.save(tmp_path / "features.npy", vectors)
    return tmp_path


def generate(inputs, out, *, check=True):
    result = subprocess.run([
        sys.executable, "-B", "-m", "scripts.make_photo_random_split",
        "--metadata", str(inputs / "metadata.parquet"),
        "--canonical-split", str(inputs / "canonical.csv"),
        "--feature-ids", str(inputs / "ids.npy"), "--features", str(inputs / "features.npy"),
        "--output-dir", str(out),
    ], cwd=REPO, capture_output=True, text=True)
    if check:
        assert result.returncode == 0, result.stderr
    return result


def test_keeps_source_families_and_reintroduces_heldout_photos(inputs):
    out = inputs / "output"
    generate(inputs, out)
    manifest = pd.read_csv(out / "main.csv.gz").set_index("id")
    assert manifest.index.is_unique
    assert set(manifest.index) == set(range(1, 61)) | set(range(-60, 0))
    originals = manifest.loc[manifest.index > 0].sort_index()
    variants = manifest.loc[-originals.index]
    assert len(originals) == 60
    assert set(originals.split) == {"train", "val", "test_in"}
    assert originals.loc[[1, 2, 3], "previous_split"].tolist() == ["buffer", "test_city", "test_region"]
    assert originals.loc[[1, 2], "has_cached_feature"].tolist() == [0, 1]
    assert not originals.is_synthetic.any()
    assert variants.is_synthetic.all()
    np.testing.assert_array_equal(originals.parent_id, originals.index)
    np.testing.assert_array_equal(variants.parent_id, originals.index)
    np.testing.assert_array_equal(variants.block, originals.block)
    np.testing.assert_array_equal(variants.source_group, originals.source_group)
    np.testing.assert_array_equal(variants.split, np.where(originals.split == "train", "train", "unused_variant"))
    np.testing.assert_array_equal(variants.has_cached_feature, originals.has_cached_feature)
    for a, b in ((2, 3), (4, 5), (8, 9)):
        assert originals.loc[a, "source_group"] == originals.loc[b, "source_group"]
    # Different originals can share the same coordinates.
    assert originals.loc[6, "source_group"] != originals.loc[7, "source_group"]
    assert originals.groupby("source_group").split.nunique().eq(1).all()
    groups = originals.groupby("source_group").split.first()
    n_train, n_val = int(0.7 * len(groups)), int(0.1 * len(groups))
    assert groups.value_counts().to_dict() == {
        "train": n_train, "val": n_val, "test_in": len(groups) - n_train - n_val,
    }
    summary = json.loads((out / "summary.json").read_text())
    assert summary["manifest_sha256"] == sha256((out / "main.csv.gz").read_bytes()).hexdigest()
    assert summary["counts"]["originals"] == 60
    assert summary["counts"]["source_groups"] == len(groups)
    assert summary["counts"]["variants"] == variants.split.value_counts().to_dict()
    for role, count in summary["counts"]["roles"].items():
        subset = originals[originals.split == role]
        assert count["originals"] == len(subset)
        assert count["with_cached_features"] == subset.has_cached_feature.sum()
        assert count["without_cached_features"] == subset.has_cached_feature.eq(0).sum()


def test_manifest_is_reproducible_independent_of_input_order(inputs):
    original, repeated, reordered = (inputs / name for name in ("original", "repeated", "reordered"))
    generate(inputs, original)
    generate(inputs, repeated)
    for name in ("main.csv.gz", "summary.json"):
        assert (original / name).read_bytes() == (repeated / name).read_bytes()

    for name in ("canonical.csv", "metadata.parquet"):
        path = inputs / name
        if path.suffix == ".csv":
            pd.read_csv(path).iloc[::-1].to_csv(path, index=False)
        else:
            pd.read_parquet(path).iloc[::-1].to_parquet(path, index=False)
    for name in ("features.npy", "ids.npy"):
        path = inputs / name
        np.save(path, np.load(path)[::-1])
    generate(inputs, reordered)
    assert (original / "main.csv.gz").read_bytes() == (reordered / "main.csv.gz").read_bytes()


def test_invalid_variant_parent_fails_before_publishing(inputs):
    meta = pd.read_parquet(inputs / "metadata.parquet")
    meta.loc[meta.id == -1, "parent_id"] = 999
    meta.to_parquet(inputs / "metadata.parquet", index=False)
    out = inputs / "invalid"
    result = generate(inputs, out, check=False)
    assert result.returncode != 0
    assert "parent" in result.stderr.lower()
    assert not (out / "main.csv.gz").exists()
    assert not (out / "summary.json").exists()
