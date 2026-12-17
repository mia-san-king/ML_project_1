"""Top-K visual retrieval re-ranked by capture-year difference."""
from __future__ import annotations

import numpy as np
import pandas as pd

from lib.geo import haversine_km
from lib.paths import META

YEAR_CAP = 50.0


def capture_years(table: pd.DataFrame) -> np.ndarray:
    """Midpoint year of the capture-date interval; NaN when missing or out of range."""
    meta = pd.read_parquet(META / "smapshot.parquet", columns=["id", "date_shot_min", "date_shot_max"])
    m = table[["id"]].merge(meta, on="id", how="left")
    a = pd.to_datetime(m.date_shot_min, errors="coerce", utc=True)
    b = pd.to_datetime(m.date_shot_max, errors="coerce", utc=True)
    mid = a + (b - a) / 2
    year = np.array(mid.dt.year + (mid.dt.dayofyear - 1) / 366.0, dtype=float)
    year[~((year >= 1800) & (year <= 2030))] = np.nan
    return year


def rerank(sim, idx, query_years, train_years, gamma: float, top_k: int):
    """Return the chosen column of ``idx`` and its score; unknown years get no penalty."""
    s, j = sim[:, :top_k], idx[:, :top_k]
    dy = np.abs(query_years[:, None] - train_years[j])
    penalty = np.where(np.isfinite(dy), np.minimum(dy, YEAR_CAP) / YEAR_CAP, 0.0)
    score = s - gamma * penalty
    best = score.argmax(axis=1)
    rows = np.arange(len(s))
    return j[rows, best], score[rows, best]


def search(sim, idx, query_years, train_years, gps_train, lat, lon, gammas, top_ks):
    """Grid over (top_k, gamma) by median error; returns all rows and the best one."""
    rows = []
    for top_k in top_ks:
        for gamma in gammas:
            nn, _ = rerank(sim, idx, query_years, train_years, gamma, top_k)
            err = haversine_km(lat, lon, gps_train[nn, 0], gps_train[nn, 1])
            rows.append({"top_k": top_k, "gamma": gamma, "median_km": float(np.median(err)),
                         "acc@1km": float((err <= 1).mean() * 100),
                         "acc@25km": float((err <= 25).mean() * 100)})
    return rows, min(rows, key=lambda r: r["median_km"])
