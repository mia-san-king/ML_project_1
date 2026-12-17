#!/usr/bin/env python3
"""Report figures as PDF: split map with capture years, and error CDFs of the key methods."""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import geopandas as gpd
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from lib.geo import haversine_km, load_boundaries, to_lv95
from lib.paths import META, RESULTS

ROOT = Path(__file__).resolve().parents[1]
COLORS = {"train": "#4C78A8", "val": "#F58518", "test_in": "#54A24B",
          "test_city": "#E45756", "test_region": "#B279A2", "buffer": "#BAB0AC"}
LABELS = {"train": "train", "val": "val", "test_in": "test-in", "test_city": "test-city (Bern)",
          "test_region": "test-region (Ticino)", "buffer": "buffer (unused)"}
METHODS = {"B1 zero-shot GeoCLIP": "B1", "B2 kNN": "B2", "A4 fine-tuned": "A4_tau5",
           "T3 fine-tuned + date": "T3", "T4 linear regression": "T4lin"}
STYLE = {"B1 zero-shot GeoCLIP": ("#888888", "--"), "B2 kNN": ("#F58518", ":"),
         "A4 fine-tuned": ("#4C78A8", "-"), "T3 fine-tuned + date": ("#E45756", "-"),
         "T4 linear regression": ("#54A24B", "-.")}
SPLIT_TITLE = {"test_in": "test-in (47,593)", "test_city": "test-city, Bern (3,377)",
               "test_region": "test-region, Ticino (13,039)"}

plt.rcParams.update({"font.size": 8, "axes.titlesize": 8, "legend.fontsize": 7,
                     "axes.spines.top": False, "axes.spines.right": False, "pdf.fonttype": 42})


def load_truth() -> pd.DataFrame:
    meta = pd.read_parquet(META / "smapshot.parquet",
                           columns=["id", "latitude", "longitude", "date_shot_min", "date_shot_max"])
    truth = pd.read_csv(ROOT / "data/splits/main.csv.gz").merge(meta, on="id")
    return truth[~truth.split.str.startswith("nadir_")]


def split_map(truth: pd.DataFrame, out: Path) -> None:
    frame = truth[truth.split.isin(COLORS)].copy()
    frame["e"], frame["n"] = to_lv95(frame.latitude.values, frame.longitude.values)
    lo = pd.to_datetime(frame.date_shot_min, errors="coerce", utc=True).dt.year
    hi = pd.to_datetime(frame.date_shot_max, errors="coerce", utc=True).dt.year
    years = ((lo + hi) / 2)[(lo <= hi) & (lo >= 1800) & (hi <= 2026)]

    switzerland, cantons = load_boundaries()
    fig, (ax, bx) = plt.subplots(1, 2, figsize=(7.0, 2.7), gridspec_kw={"width_ratios": [1.75, 1]})
    cantons.boundary.plot(ax=ax, linewidth=0.3, color="#555555")
    gpd.GeoSeries([switzerland], crs=2056).boundary.plot(ax=ax, linewidth=0.6, color="black")
    for name in COLORS:
        part = frame[frame.split == name]
        ax.scatter(part.e, part.n, s=0.15, c=COLORS[name], linewidths=0, rasterized=True,
                   label=f"{LABELS[name]} ({len(part):,})")
    ax.set_aspect("equal")
    km = plt.FuncFormatter(lambda v, _: f"{v / 1e3:.0f}")
    ax.xaxis.set_major_formatter(km)
    ax.yaxis.set_major_formatter(km)
    ax.set(xlabel="LV95 easting (km)", ylabel="LV95 northing (km)", title="(a) Spatial split")
    ax.set_ylim(None, ax.get_ylim()[1] + 55_000)
    ax.legend(markerscale=14, loc="upper left", frameon=False, fontsize=6, handletextpad=0.1,
              borderaxespad=0.1, ncol=3, columnspacing=0.6)

    bx.hist(years, bins=np.arange(1840, 2031, 5), color="#4C78A8")
    bx.set(xlabel="capture year (interval midpoint)", ylabel="images",
           title=f"(b) Capture date ({len(years) / len(frame):.0%} dated)")
    fig.tight_layout(pad=0.3)
    fig.savefig(out, dpi=300)
    print(f"wrote {out}")


def error_cdf(truth: pd.DataFrame, out: Path) -> None:
    errs = {}
    for name, run in METHODS.items():
        p = pd.read_parquet(RESULTS / "preds" / f"{run}.parquet")
        p = p[p.split.isin(SPLIT_TITLE)].merge(truth[["id", "latitude", "longitude"]], on="id")
        p["err"] = haversine_km(p.latitude.values, p.longitude.values, p.lat_pred.values, p.lon_pred.values)
        errs[name] = p
    common = set.intersection(*(set(e.id) for e in errs.values()))

    xs = np.logspace(-1, 3, 400)
    fig, axes = plt.subplots(1, 3, figsize=(7.0, 2.1), sharey=True)
    for ax, split in zip(axes, SPLIT_TITLE):
        for name, e in errs.items():
            x = np.sort(e.err[(e.split == split) & e.id.isin(common)].values)
            color, ls = STYLE[name]
            ax.plot(xs, np.searchsorted(x, xs, side="right") / len(x) * 100, color=color, ls=ls,
                    lw=1.4 if name.startswith(("T3", "T4")) else 1.0, label=name)
        for t in (1, 5, 25):
            ax.axvline(t, color="grey", lw=0.5, ls=":")
        ax.set(xscale="log", xlim=(0.1, 1000), ylim=(0, 100), title=SPLIT_TITLE[split], xlabel="error (km)")
        ax.grid(alpha=0.25)
    axes[0].set_ylabel("images within error (%)")
    axes[1].legend(frameon=False, loc="upper left", fontsize=6)
    fig.tight_layout(pad=0.3)
    fig.savefig(out)
    print(f"wrote {out}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=ROOT / "doc/notebooks/report/figures")
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    truth = load_truth()
    split_map(truth, args.out / "data_split.pdf")
    error_cdf(truth, args.out / "error_cdf.pdf")


if __name__ == "__main__":
    main()
