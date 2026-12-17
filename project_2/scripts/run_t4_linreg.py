#!/usr/bin/env python3
"""T4 (Yang Zhang): ordinary least squares from [CLIP 768-d, 3 date features] to LV95."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
from shapely import contains_xy, points
from shapely.ops import nearest_points

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from lib.baseline_infer import load_feature_tables
from lib.geo import TO_LV95, haversine_km, load_boundaries
from lib.paths import META, RESULTS
from pyproj import Transformer

EVAL_SPLITS = ["val", "test_in", "test_city", "test_region"]
ORIGIN = np.array([2_600_000.0, 1_200_000.0])


def date_features(table: pd.DataFrame) -> np.ndarray:
    """[(mid-1950)/100, half-width/100, valid], zeros when the interval is unusable."""
    meta = pd.read_parquet(META / "smapshot.parquet", columns=["id", "date_shot_min", "date_shot_max"])
    m = table[["id"]].merge(meta, on="id", how="left")
    lo = pd.to_datetime(m.date_shot_min, errors="coerce", utc=True).dt.year.to_numpy(float)
    hi = pd.to_datetime(m.date_shot_max, errors="coerce", utc=True).dt.year.to_numpy(float)
    ok = np.isfinite(lo) & np.isfinite(hi) & (lo <= hi) & (lo >= 1800) & (hi <= 2026)
    out = np.zeros((len(m), 3))
    out[ok, 0] = ((lo[ok] + hi[ok]) / 2 - 1950) / 100
    out[ok, 1] = (hi[ok] - lo[ok]) / 2 / 100
    out[ok, 2] = 1.0
    return out


def clip_to_border(xy: np.ndarray, border) -> np.ndarray:
    xy = xy.copy()
    outside = ~contains_xy(border, xy[:, 0], xy[:, 1])
    for i in np.flatnonzero(outside):
        p = nearest_points(border.boundary, points(xy[i]))[0]
        xy[i] = p.x, p.y
    return xy


def main():
    feats, _, table = load_feature_tables()
    table = table[table.split.isin(["train", *EVAL_SPLITS])].reset_index(drop=True)
    x = np.hstack([np.asarray(feats[table.feat_idx.values], dtype=np.float64),
                   date_features(table), np.ones((len(table), 1))])
    e, n = TO_LV95.transform(table.longitude.values, table.latitude.values)
    y = (np.column_stack([e, n]) - ORIGIN) / 1000.0

    train = table.split.values == "train"
    w, *_ = np.linalg.lstsq(x[train], y[train], rcond=None)
    print(f"fit on {train.sum():,} train images", flush=True)

    border, _ = load_boundaries()
    ev = ~train
    xy = clip_to_border(x[ev] @ w * 1000.0 + ORIGIN, border)
    lon, lat = Transformer.from_crs(2056, 4326, always_xy=True).transform(xy[:, 0], xy[:, 1])
    pred = table.loc[ev, ["id", "split", "latitude", "longitude", "view_type"]].copy()
    pred["lat_pred"], pred["lon_pred"] = lat, lon

    out = RESULTS / "preds" / "T4lin.parquet"
    pred[["id", "split", "lat_pred", "lon_pred"]].to_parquet(out, index=False)
    pred["err"] = haversine_km(pred.latitude.values, pred.longitude.values, lat, lon)
    for split, g in pred.groupby("split"):
        print(f"{split:12s} n={len(g):6d} median={g.err.median():6.2f} km  "
              f"<=25km={100 * (g.err <= 25).mean():5.2f}%")
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
