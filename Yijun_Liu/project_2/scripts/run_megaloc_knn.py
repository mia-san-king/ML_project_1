#!/usr/bin/env python3
"""M0: MegaLoc top-1 retrieval over train photos. M1: top-K re-ranked by capture year (K, gamma on val)."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from lib.baseline_infer import QUERY_SPLITS_B2, SPLIT_CSV, save_json_metrics
from lib.geoclip_ops import knn_predict
from lib.knn_time import capture_years, rerank, search
from lib.metrics import evaluate
from lib.paths import FEATS, META, RESULTS

TOP_KS = [1, 5, 10, 20, 50, 100]
GAMMAS = [0.0, 0.02, 0.05, 0.1, 0.2, 0.35, 0.5, 0.75, 1.0]


def load_table() -> tuple[np.ndarray, pd.DataFrame]:
    feats = np.load(FEATS / "megaloc.npy", mmap_mode="r")
    ids = np.load(FEATS / "megaloc_ids.npy")
    meta = pd.read_parquet(META / "smapshot.parquet", columns=["id", "latitude", "longitude", "view_type"])
    table = pd.read_csv(SPLIT_CSV).merge(meta, on="id")
    table = table[table.id.isin(ids)].copy()
    table["feat_idx"] = table.id.map({int(i): k for k, i in enumerate(ids)})
    return feats, table


def save(name: str, queries: pd.DataFrame, train: pd.DataFrame, nn: np.ndarray, score: np.ndarray, truth):
    gps = train[["latitude", "longitude"]].to_numpy(float)
    out = queries[["id", "split"]].copy()
    out["lat_pred"], out["lon_pred"] = gps[nn, 0], gps[nn, 1]
    out["score"], out["neighbor_id"] = score, train.id.to_numpy()[nn]
    out.to_parquet(RESULTS / "preds" / f"{name}.parquet", index=False)
    metrics, _ = evaluate(out, truth)
    save_json_metrics(name, metrics)
    for _, r in metrics[metrics.view_type == "all"].iterrows():
        print(f"{name} {r.split:12s} median={r.median_km:7.2f} km  <=1={r['acc@1km']:5.1f}%  "
              f"<=5={r['acc@5km']:5.1f}%  <=25={r['acc@25km']:5.1f}%", flush=True)


def main():
    feats, table = load_table()
    train = table[table.split == "train"].reset_index(drop=True)
    queries = table[table.split.isin(QUERY_SPLITS_B2)].reset_index(drop=True)
    print(f"train={len(train):,} queries={len(queries):,}", flush=True)

    pred_dir = RESULTS / "preds"
    cached_ids = pred_dir / "megaloc_top100_ids.npy"
    if cached_ids.exists() and np.array_equal(np.load(cached_ids), queries.id.values):
        sim = np.load(pred_dir / "megaloc_top100_sim.npy").astype(np.float32)
        neighbor_ids = np.load(pred_dir / "megaloc_top100_neighbor_ids.npy")
        row = pd.Series(np.arange(len(train)), index=train.id.to_numpy())
        idx = row.loc[neighbor_ids.ravel()].to_numpy().reshape(neighbor_ids.shape)
        print("loaded cached top-100", flush=True)
    else:
        f_train = np.asarray(feats[train.feat_idx.values], dtype=np.float16)
        f_query = np.asarray(feats[queries.feat_idx.values], dtype=np.float16)
        _, sim, idx = knn_predict(f_query, f_train, train[["latitude", "longitude"]].values,
                                  k=max(TOP_KS), chunk=2048, device="cuda")
        np.save(pred_dir / "megaloc_top100_ids.npy", queries.id.values)
        np.save(pred_dir / "megaloc_top100_sim.npy", sim.astype(np.float16))
        np.save(pred_dir / "megaloc_top100_neighbor_ids.npy", train.id.values[idx])

    train_years, query_years = capture_years(train), capture_years(queries)
    gps_train = train[["latitude", "longitude"]].to_numpy(float)
    val = queries.split.values == "val"
    rows, best = search(sim[val], idx[val], query_years[val], train_years, gps_train,
                        queries.latitude.values[val], queries.longitude.values[val], GAMMAS, TOP_KS)
    print(f"val best top_k={best['top_k']} gamma={best['gamma']} median={best['median_km']:.2f} "
          f"<=25={best['acc@25km']:.1f}%", flush=True)
    (RESULTS / "metrics" / "M1_search.json").write_text(json.dumps({"best": best, "grid": rows}, indent=2))

    truth = table[["id", "latitude", "longitude", "view_type", "block"]]
    nn0, s0 = rerank(sim, idx, query_years, train_years, 0.0, 1)
    save("M0", queries, train, nn0, s0, truth)
    nn1, s1 = rerank(sim, idx, query_years, train_years, best["gamma"], best["top_k"])
    save("M1", queries, train, nn1, s1, truth)


if __name__ == "__main__":
    torch.backends.cuda.matmul.allow_tf32 = True
    main()
