"""Freeze a 70/10/20 photo split, keeping each identified source in one role."""
import argparse
import gzip
import io
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd

from models.t8_error.experiment import sha
from models.t9_reliability.eligibility import NEAR_DUPLICATE_COSINE, source_groups


ELIGIBLE = {"train", "val", "test_in", "test_city", "test_region", "buffer"}
ROLES = ("train", "val", "test_in")
META_COLUMNS = ["id", "parent_id", "owner_id", "original_id", "image_url", "is_synthetic"]


def validate_sources(meta, canonical, ids, vectors):
    for name, values in (("metadata", meta.id), ("original split", canonical.id),
                         ("feature cache", pd.Series(ids))):
        if (not pd.api.types.is_integer_dtype(values) or values.isna().any()
                or not values.is_unique or values.eq(0).any()):
            raise ValueError(f"{name} needs unique, nonzero integer IDs")
    real_ids = pd.Index(meta.loc[meta.id.gt(0), "id"])
    if not real_ids.sort_values().equals(pd.Index(canonical.id).sort_values()):
        raise ValueError("Original-photo metadata IDs and canonical split IDs differ")
    if (meta.is_synthetic.isna().any()
            or not meta.is_synthetic.eq(meta.id.lt(0)).all()):
        raise ValueError("Synthetic flags and signed photo IDs disagree")
    variants = meta.loc[meta.id.lt(0)]
    if (variants.parent_id.isna().any() or not variants.parent_id.eq(-variants.id).all()
            or not variants.parent_id.isin(real_ids).all()):
        raise ValueError("Each synthetic variant must identify its real parent")
    if vectors.ndim != 2 or not len(ids) or len(vectors) != len(ids) or not pd.Index(ids).isin(meta.id).all():
        raise ValueError("Feature rows, feature IDs and metadata IDs do not align")
    old_roles = ELIGIBLE | {"outside", "missing"}
    allowed = old_roles | {"nadir_" + role for role in old_roles}
    if not canonical.split.isin(allowed).all() or canonical.block.isna().any():
        raise ValueError("Unknown original split or missing geographic block")


def assign_roles(canonical, meta, group_for_id, ids, seed):
    parents = canonical.loc[canonical.split.isin(ELIGIBLE), ["id", "split", "block"]]
    parents = parents.rename(columns={"id": "parent_id", "split": "previous_split"})
    records = meta[["id"]].copy()
    records["parent_id"] = records.id.abs()
    records = records.merge(parents, on="parent_id", how="inner", validate="many_to_one")
    records["source_group"] = records.id.map(group_for_id)
    if records.source_group.isna().any():
        raise ValueError("Source-group assignment is incomplete")

    groups = np.sort(records.source_group.unique())
    rng = np.random.Generator(np.random.PCG64(seed))
    rng.shuffle(groups)
    n_train, n_val = len(groups) * 70 // 100, len(groups) * 10 // 100
    if not n_train or not n_val:
        raise ValueError("Too few independent sources for a 70/10/20 split")
    labels = np.repeat(ROLES, [n_train, n_val, len(groups) - n_train - n_val])
    records["split"] = records.source_group.map(pd.Series(labels, index=groups))
    synthetic = records.id.lt(0)
    records.loc[synthetic & records.split.ne("train"), "split"] = "unused_variant"
    records["is_synthetic"] = synthetic.astype("int8")
    records["has_cached_feature"] = records.id.isin(ids).astype("int8")

    real = records.loc[~synthetic].set_index("id")
    active = records.loc[records.split.ne("unused_variant")]
    if (not records.id.is_unique or real.groupby("source_group").split.nunique().gt(1).any()
            or active.groupby("source_group").split.nunique().gt(1).any()
            or not real.index.equals(pd.Index(records.loc[~synthetic, "parent_id"]))):
        raise ValueError("Invalid original identity or active source crossing partitions")
    child = records.loc[synthetic]
    if (not child.source_group.eq(child.parent_id.map(real.source_group)).all()
            or not child.split.eq("train").eq(child.parent_id.map(real.split).eq("train")).all()):
        raise ValueError("Variant role or source group conflicts with its parent")
    columns = ["id", "split", "block", "parent_id", "source_group", "is_synthetic",
               "has_cached_feature", "previous_split"]
    return records.sort_values("id").reset_index(drop=True)[columns]


def summarize(records):
    real = records.loc[records.is_synthetic.eq(0)]
    report = {}
    for role in ROLES:
        selected = real.loc[real.split.eq(role)]
        report[role] = {
            "originals": len(selected),
            "source_groups": selected.source_group.nunique(),
            "with_cached_features": int(selected.has_cached_feature.sum()),
            "without_cached_features": int(selected.has_cached_feature.eq(0).sum()),
            "previous_split": selected.previous_split.value_counts().sort_index().to_dict(),
        }
    variants = records.loc[records.is_synthetic.eq(1)]
    group_sizes = real.groupby("source_group").size()
    return {
        "originals": len(real),
        "source_groups": len(group_sizes),
        "source_group_sizes": group_sizes.value_counts().sort_index().to_dict(),
        "roles": report,
        "variants": {"train": int(variants.split.eq("train").sum()),
                     "unused_variant": int(variants.split.eq("unused_variant").sum())},
    }


def build(metadata, canonical_split, feature_ids, features, output_dir, seed=0):
    if output_dir.exists():
        raise FileExistsError(f"Choose a new output directory: {output_dir}")
    meta = pd.read_parquet(metadata, columns=META_COLUMNS)
    canonical = pd.read_csv(canonical_split, usecols=["id", "block", "split"])
    ids = np.load(feature_ids, allow_pickle=False)
    vectors = np.load(features, mmap_mode="r", allow_pickle=False)
    validate_sources(meta, canonical, ids, vectors)
    groups, alias_counts = source_groups(meta, ids, vectors)
    records = assign_roles(canonical, meta, groups, ids, seed)
    inputs = {"metadata": metadata, "canonical_split": canonical_split,
              "feature_ids": feature_ids, "features": features}
    summary = {
        "seed": seed, "rng": "numpy.PCG64", "group_fractions": [0.7, 0.1, 0.2],
        "eligible_original_roles": sorted(ELIGIBLE), "canonical_originals": len(canonical),
        "excluded_originals_by_previous_split": canonical.loc[
            ~canonical.split.isin(ELIGIBLE), "split"].value_counts().sort_index().to_dict(),
        "counts": summarize(records), "alias_counts_across_snapshot": alias_counts,
        "near_duplicate_cosine_threshold": NEAR_DUPLICATE_COSINE,
        "identity_checks": ["parent_id", "owner_id and original_id", "canonical archive URL",
                            "identical cached feature", "near-identical cached feature"],
        "visual_coverage": "Feature checks cover cached IDs. Differently cropped or separately catalogued copies may remain.",
        "input_sha256": {name: sha(path) for name, path in inputs.items()},
    }

    output_dir.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output_dir.parent) as staging:
        release = Path(staging) / "release"
        release.mkdir()
        manifest = release / "main.csv.gz"
        with manifest.open("wb") as raw, gzip.GzipFile(
                filename="", mode="wb", fileobj=raw, mtime=0) as zipped:
            with io.TextIOWrapper(zipped, encoding="utf-8", newline="") as stream:
                records.to_csv(stream, index=False, lineterminator="\n")
        summary["manifest_sha256"] = sha(manifest)
        (release / "summary.json").write_text(
            json.dumps(summary, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        release.rename(output_dir)
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for option in ("metadata", "canonical-split", "feature-ids", "features", "output-dir"):
        parser.add_argument("--" + option, type=Path, required=True)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    print(json.dumps(build(**vars(args))["counts"], indent=2))
