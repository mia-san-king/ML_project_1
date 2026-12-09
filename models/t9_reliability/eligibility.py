"""Identify independent covered-gallery development queries for the paired T8/T9 fit."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
import re
from urllib.parse import parse_qsl, urlencode, urlsplit

import numpy as np
import pandas as pd
from scipy.spatial import cKDTree
from sklearn.decomposition import PCA

from models.t8_error.experiment import sha


NEAR_DUPLICATE_COSINE = 0.999
IIIF_RENDER = re.compile(r"/(?:full|square|pct:[\d.,]+|[\d,]+)/[^/]+/[!\d.]+/(?:default|color|gray|bitonal|native)\.[^/]+$", re.I)


def canonical_image_url(value):
    """Keep the archive asset (including query identifiers); drop IIIF rendering options."""
    if pd.isna(value) or not str(value).strip():
        return None
    url = urlsplit(str(value).strip())
    params = []
    for key, item in parse_qsl(url.query, keep_blank_values=True):
        if key.casefold() == "iiif":
            item = IIIF_RENDER.sub("", item)
        params.append((key, item))
    path = IIIF_RENDER.sub("", url.path) if not params else url.path
    return (url.netloc.lower(), path, urlencode(sorted(params)))


def unit_rows(raw):
    array = np.asarray(raw, dtype=np.float32)
    norms = np.linalg.norm(array, axis=1, keepdims=True)
    if not np.isfinite(norms).all() or (norms <= 0).any():
        raise ValueError("Missing or invalid Gao feature")
    return array / norms


def near_pairs(vectors):
    """Exhaustively screen an orthogonal projection, then verify in the full embedding."""
    # Projection cannot increase Euclidean distance. PCA only accelerates the search.
    stride = max(1, len(vectors) // 8192)
    sample = unit_rows(vectors[::stride])
    ndims = min(12, *sample.shape)
    basis = PCA(n_components=ndims, svd_solver="randomized", random_state=42).fit(sample).components_.T
    projected = np.empty((len(vectors), ndims), dtype=np.float32)
    for start in range(0, len(vectors), 2048):
        rows = slice(start, start + 2048)
        projected[rows] = unit_rows(vectors[rows]) @ basis
    tree = cKDTree(projected)
    radius = np.sqrt(2 * (1 - NEAR_DUPLICATE_COSINE)) + 1e-5
    for start in range(0, len(vectors), 1024):
        matches = tree.query_ball_point(projected[start:start+1024], radius)
        for row, neighbors in enumerate(matches, start):
            other = np.asarray([j for j in neighbors if j > row], dtype=np.intp)
            if len(other):
                similarities = unit_rows(vectors[other]) @ unit_rows(vectors[row:row+1])[0]
                for j in other[similarities >= NEAR_DUPLICATE_COSINE]:
                    yield row, j


def source_groups(meta, ids, vectors):
    """Return one deterministic positive parent ID per connected set of source aliases."""
    if (len(ids) != len(vectors) or not pd.Index(ids).is_unique or not meta.id.is_unique
            or not pd.Index(ids).isin(meta.id).all() or (meta.id == 0).any()):
        raise ValueError("Feature rows and metadata IDs do not align")
    real = meta.loc[meta.id.gt(0)]
    variants = meta.loc[meta.id.lt(0), ["id", "parent_id"]]
    if variants.parent_id.isna().any() or not (variants.parent_id == -variants.id).all():
        raise ValueError("Invalid synthetic parent")
    if not variants.parent_id.isin(real.id).all():
        raise ValueError("Missing synthetic parent")
    parents = {i: i for i in real.id}

    def root(photo):
        while photo != parents[photo]:
            parents[photo] = parents[parents[photo]]
            photo = parents[photo]
        return photo

    def join(first, second):
        a, b = root(abs(first)), root(abs(second))
        parents[max(a, b)] = min(a, b)

    counts = {}
    for name, keys in (
        ("owner_original", zip(real.owner_id, real.original_id)),
        ("canonical_url", (canonical_image_url(u) for u in real.image_url)),
        ("identical_feature", (sha256(v).digest() for v in vectors)),
    ):
        seen = {}
        matches = 0
        for photo, key in zip(ids if name == "identical_feature" else real.id, keys):
            if key is None or (name == "owner_original" and
                               (pd.isna(key[0]) or pd.isna(key[1]) or not str(key[1]).strip())):
                continue
            if key in seen:
                matches += 1
                join(photo, seen[key])
            else:
                seen[key] = photo
        counts[name + "_alias_rows"] = matches
    n_pairs = 0
    for left, right in near_pairs(vectors):
        n_pairs += 1
        join(ids[left], ids[right])
    counts["near_or_identical_feature_pairs"] = n_pairs
    mapping = {int(i):int(root(abs(i))) for i in meta.id}
    return mapping, counts


def filter_candidates(candidates, split, groups):
    """Isolate sources from reference/test sets; deduplicate remaining development photos."""
    required = {"id", "block", "region"}
    if not required.issubset(candidates.columns) or candidates[list(required)].isna().any().any():
        raise ValueError("Invalid canton development ownership")
    if not split.id.is_unique or not candidates.id.is_unique or (candidates.id <= 0).any():
        raise ValueError("Invalid or repeated development ID")
    assigned = split.set_index("id").split
    if not (assigned.loc[candidates.id] == "val").all():
        raise ValueError("Every development candidate must be a canonical validation query")
    rows = candidates.copy().sort_values("id")
    rows["group"] = rows.id.map(groups)
    outside = split.loc[~split.id.isin(rows.id)]
    if rows.group.isna().any() or outside.id.map(groups).isna().any():
        raise ValueError("Missing source group")
    external = rows.group.isin(outside.id.map(groups))
    # Aliases in different cantons might be used to fit or tune the other canton expert.
    multiple_cantons = rows.groupby("group").region.transform("nunique") > 1
    filtered = rows.loc[~(external | multiple_cantons)].drop_duplicates("group", keep="first").copy()
    filtered["source_group"] = filtered.group
    return filtered, {
        "initial_canton_queries": len(rows),
        "external_source_rows": int(external.sum()),
        "multi_canton_source_rows_after_external_check": int((multiple_cantons & ~external).sum()),
        "repeated_development_source_rows": int((~external & ~multiple_cantons).sum()) - len(filtered),
        "eligible_sources": len(filtered),
    }


def build(dataset, official_split, canton_splits, output):
    split = pd.read_csv(official_split, usecols=["id", "split", "block"])
    validation = split.loc[split.split.eq("val"), ["id", "block"]]
    manifest_path = canton_splits / "manifest.json"
    manifest = json.loads(manifest_path.read_text())
    if manifest["reserve_canton"] != "Graubünden":
        raise ValueError("Wrong canton experiment")
    frames = []
    split_hashes = {}
    for region, spec in sorted(manifest["regions"].items()):
        if spec["role"] != "development":
            continue
        file = canton_splits / spec["file"]
        split_hashes[region] = sha(file)
        if split_hashes[region] != spec["split_sha256"]:
            raise ValueError(f"Stale canton split {region}")
        canton = pd.read_csv(file, usecols=["id","split","block"])
        q = canton.loc[canton.split.eq("query"), ["id", "block"]]
        relevant = q.merge(validation, on="id", validate="one_to_one", suffixes=("","_canonical"))
        if len(relevant) != spec["query_from_val"] or not relevant.block.eq(relevant.block_canonical).all():
            raise ValueError(f"Unexpected canton query counts or blocks in {region}")
        frames.append(relevant[["id","block"]].assign(region=region))
    if len(frames) != 24:
        raise ValueError("Expected 24 development cantons")
    meta_path = dataset / "meta/smapshot.parquet"
    ids_path = dataset / "features/clip_vitl14_ids.npy"
    feature_path = dataset / "features/clip_vitl14.npy"
    ids = np.load(ids_path, allow_pickle=False)
    if set(ids) != set(split.id):
        raise ValueError("Official fold and feature IDs disagree")
    cols = ["id","parent_id","owner_id","original_id","image_url"]
    groups, alias_counts = source_groups(pd.read_parquet(meta_path, columns=cols), ids,
                                         np.load(feature_path, mmap_mode="r", allow_pickle=False))
    candidates = pd.concat(frames, ignore_index=True)
    eligible, counts = filter_candidates(candidates, split, groups)
    output.parent.mkdir(parents=True, exist_ok=True)
    eligible.to_parquet(output, index=False)
    receipt = {
        "description": "Canonical validation photos held out by their canton expert. Sources related to a noneligible photo in the full official split are removed. One original per remaining connected source is retained.",
        "near_duplicate_cosine_threshold": NEAR_DUPLICATE_COSINE,
        "limitations": "Archive identifiers and the original Gao feature-space near-duplicate check can miss differently cropped, edited or separately catalogued photographs.",
        "source_rules": ["abs(id) for synthetic parents", "owner_id + original_id", "canonical archive image URL, including IIIF asset id", "identical cached embedding bytes SHA-256", "full Gao cosine >= threshold confirmed after exact radius search in an orthogonal projection"],
        "counts": {**alias_counts,**counts, "canonical_validation":len(validation)},
        "regions": eligible.region.value_counts().sort_index().to_dict(),
        "input_hashes": {"features":sha(feature_path), "ids":sha(ids_path),"metadata":sha(meta_path),
                         "official_split":sha(official_split), "canton_manifest":sha(manifest_path),
                         "canton_splits":split_hashes},
        "eligible_parquet_sha256": sha(output),
    }
    output.with_suffix(".json").write_text(json.dumps(receipt, indent=2)+"\n")
    print(json.dumps(receipt["counts"]), flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for name in ("dataset", "official-split", "canton-splits", "output"):
        cli.add_argument("--"+name, type=Path, required=True)
    args = cli.parse_args()
    build(args.dataset, args.official_split, args.canton_splits, args.output)
