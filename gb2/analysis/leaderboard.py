"""Reproduce the GEO-Bench-2 leaderboard scoring offline.

Loads every submission in the Leaderboard repo (and optionally our own result CSVs),
normalises with the leaderboard's fixed per-dataset ranges and aggregates each capability
with the same interquartile mean (IQM) over (dataset, seed) rows.

    python -m gb2.analysis.leaderboard --leaderboard ../GEO-Bench-2-Leaderboard [--ours results.csv ...]
"""
from __future__ import annotations

import argparse
import glob
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import trim_mean

BIOMASSTERS_STD = 0.2537951171398163

DIMENSIONS = {
    "Core": ["kuro_siwo", "pastis", "burn_scars", "cloudsen12", "flair2", "spacenet7", "benv2",
             "treesatai", "biomassters", "fotw", "substation", "everwatch"],
    "Multi-Spectral": ["benv2", "biomassters", "pastis", "so2sat", "cloudsen12", "spacenet2", "burn_scars", "fotw"],
    "Multi-Temporal": ["kuro_siwo", "pastis", "biomassters", "dynamic_earthnet"],
    "Pixel-wise": ["kuro_siwo", "pastis", "burn_scars", "spacenet2", "cloudsen12", "caffe", "flair2",
                   "dynamic_earthnet", "biomassters", "spacenet7", "fotw"],
    "Classification": ["so2sat", "forestnet", "benv2", "treesatai"],
    "Detection": ["substation", "everwatch", "nzcattle", "pastis_r"],
    "<10m": ["spacenet2", "treesatai", "flair2", "dynamic_earthnet", "spacenet7"],
    ">=10m": ["biomassters", "so2sat", "kuro_siwo", "cloudsen12", "pastis", "benv2", "forestnet",
              "burn_scars", "caffe", "fotw"],
    "RGB/NIR": ["flair2", "treesatai", "dynamic_earthnet", "spacenet7", "fotw"],
}
ALL_DATASETS = sorted({d for v in DIMENSIONS.values() for d in v})


def load_submissions(leaderboard: Path) -> pd.DataFrame:
    frames = []
    for f in sorted(glob.glob(str(leaderboard / "results" / "*" / "results_and_parameters.csv"))):
        df = pd.read_csv(f)
        df["submission"] = Path(f).parent.name[:8]
        frames.append(df)
    return pd.concat(frames, ignore_index=True)


def scale_ours(df: pd.DataFrame) -> pd.DataFrame:
    """Convert raw biomassters RMSE to the leaderboard's higher-is-better scale.

    The published result files already store the converted value, so this is applied to our
    own result CSVs only.
    """
    df = df.copy()
    is_rmse = (df["dataset"] == "biomassters") & df["Metric"].str.lower().str.contains("rmse")
    df.loc[is_rmse, "test metric"] = 1 - df.loc[is_rmse, "test metric"] * BIOMASSTERS_STD
    return df


def prepare(df: pd.DataFrame, leaderboard: Path) -> pd.DataFrame:
    """Add the normalised metric using the leaderboard's fixed per-dataset ranges."""
    df = df.copy()
    ranges = json.loads((leaderboard / "utils/normalizer/leaderboard_combined/normalizer.json").read_text())
    lo = df["dataset"].map(lambda d: ranges[d][0])
    hi = df["dataset"].map(lambda d: ranges[d][1])
    df["norm"] = (df["test metric"] - lo) / (hi - lo)
    df["model"] = df["backbone"] + "|" + df["frozen_or_full_ft"] + "|" + df["submission"]
    return df


def iqm(x) -> float:
    return float(trim_mean(np.asarray(x, dtype=float), proportiontocut=0.25, axis=None))


def capability_table(df: pd.DataFrame) -> pd.DataFrame:
    rows = {}
    for model, g in df.groupby("model"):
        have = set(g["dataset"])
        rows[model] = {
            dim: iqm(g[g["dataset"].isin(ds)]["norm"]) if set(ds) <= have else np.nan
            for dim, ds in DIMENSIONS.items()
        }
    return pd.DataFrame(rows).T.sort_values("Core", ascending=False)


def dataset_table(df: pd.DataFrame, value: str = "test metric") -> pd.DataFrame:
    return df.groupby(["model", "dataset"])[value].mean().unstack("dataset")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--leaderboard", type=Path, required=True)
    ap.add_argument("--ours", type=Path, nargs="*", default=[])
    ap.add_argument("--raw", action="store_true", help="also print raw per-dataset means")
    args = ap.parse_args()

    df = load_submissions(args.leaderboard)
    for f in args.ours:
        o = scale_ours(pd.read_csv(f))
        o["submission"] = "OURS"
        df = pd.concat([df, o], ignore_index=True)
    df = prepare(df, args.leaderboard)

    pd.set_option("display.width", 320, "display.max_rows", 500, "display.max_columns", 50,
                  "display.float_format", "{:.3f}".format)
    print("== capability scores (IQM of normalised seeds) ==")
    print(capability_table(df))
    print("\n== normalised per-dataset means ==")
    print(dataset_table(df, "norm")[ALL_DATASETS].loc[capability_table(df).index])
    if args.raw:
        print("\n== raw per-dataset means ==")
        print(dataset_table(df)[ALL_DATASETS].loc[capability_table(df).index])


if __name__ == "__main__":
    main()
