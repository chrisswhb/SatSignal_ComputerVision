#!/usr/bin/env python3
"""
Stage 4 — Signal Aggregation and Financial Correlation

Merges:
  - YOLO counts: data/detections/counts.csv
  - CAE errors: models/cae/cae_recon_error.csv
  - Costco financials: data/financial/yearly_financials.csv

Main financial target:
  total_revenue_yoy_pct

Usage:
  python src/stage4_signal.py
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]

COUNTS_CSV = ROOT / "data" / "detections" / "counts.csv"
CAE_CSV = ROOT / "models" / "cae" / "cae_recon_error.csv"
FIN_CSV = ROOT / "data" / "financial" / "yearly_financials.csv"

OUT_DIR = ROOT / "data" / "final"
OUT_LOCATION_YEAR = OUT_DIR / "stage4_location_year.csv"
OUT_YEARLY_SIGNAL = OUT_DIR / "stage4_yearly_signal.csv"
OUT_METRICS = OUT_DIR / "stage4_metrics.json"

FIN_TARGETS = [
    "total_revenue_yoy_pct",
    "net_sales_yoy_pct",
    "net_income_yoy_pct",
    "eps_yoy_pct",
]


def zscore_by_group(df: pd.DataFrame, value_col: str, group_col: str) -> pd.Series:
    def _z(x: pd.Series) -> pd.Series:
        std = x.std(ddof=0)
        if pd.isna(std) or std == 0:
            return pd.Series(np.zeros(len(x)), index=x.index)
        return (x - x.mean()) / std

    return df.groupby(group_col)[value_col].transform(_z)


def corr_metrics(x: pd.Series, y: pd.Series) -> dict:
    valid = x.notna() & y.notna()
    if valid.sum() < 3:
        return {"n": int(valid.sum()), "pearson": None, "spearman": None}

    return {
        "n": int(valid.sum()),
        "pearson": float(x[valid].corr(y[valid], method="pearson")),
        "spearman": float(x[valid].corr(y[valid], method="spearman")),
    }


def direction_accuracy(signal: pd.Series, target: pd.Series) -> float | None:
    valid = signal.notna() & target.notna()
    if valid.sum() < 3:
        return None

    s = np.sign(signal[valid])
    t = np.sign(target[valid])

    keep = (s != 0) & (t != 0)
    if keep.sum() == 0:
        return None

    return float((s[keep] == t[keep]).mean())


def label_signal(x: float, neutral_band: float = 0.25) -> str:
    if pd.isna(x):
        return "unknown"
    if x > neutral_band:
        return "bullish"
    if x < -neutral_band:
        return "bearish"
    return "neutral"


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    for path in [COUNTS_CSV, CAE_CSV, FIN_CSV]:
        if not path.exists():
            print(f"[ERROR] Missing file: {path}")
            sys.exit(1)

    counts = pd.read_csv(COUNTS_CSV)
    cae = pd.read_csv(CAE_CSV)
    fin = pd.read_csv(FIN_CSV)

    counts.columns = [c.strip().lower() for c in counts.columns]
    cae.columns = [c.strip().lower() for c in cae.columns]
    fin.columns = [c.strip().lower() for c in fin.columns]

    required_counts = {"location", "year", "count"}
    required_cae = {"location", "year", "recon_error"}
    required_fin = {"naip_year", *FIN_TARGETS}

    if not required_counts.issubset(counts.columns):
        raise ValueError(f"counts.csv missing: {required_counts - set(counts.columns)}")

    if not required_cae.issubset(cae.columns):
        raise ValueError(f"cae_recon_error.csv missing: {required_cae - set(cae.columns)}")

    if not required_fin.issubset(fin.columns):
        raise ValueError(f"financial CSV missing: {required_fin - set(fin.columns)}")

    counts["year"] = counts["year"].astype(int)
    cae["year"] = cae["year"].astype(int)
    fin["naip_year"] = fin["naip_year"].astype(int)

    counts["count"] = pd.to_numeric(counts["count"], errors="coerce")
    cae["recon_error"] = pd.to_numeric(cae["recon_error"], errors="coerce")

    for col in FIN_TARGETS:
        fin[col] = pd.to_numeric(fin[col], errors="coerce")

    # Aggregate multiple images per location-year
    counts_agg = (
        counts.dropna(subset=["count"])
        .groupby(["location", "year"], as_index=False)
        .agg(
            car_count=("count", "mean"),
            n_count_images=("count", "size"),
            flagged=("flagged", "max") if "flagged" in counts.columns else ("count", "size"),
        )
    )

    cae_agg = (
        cae.dropna(subset=["recon_error"])
        .groupby(["location", "year"], as_index=False)
        .agg(
            cae_error=("recon_error", "mean"),
            n_cae_images=("recon_error", "size"),
        )
    )

    df = counts_agg.merge(cae_agg, on=["location", "year"], how="outer")

    # Per-location normalization
    df["count_z"] = zscore_by_group(df, "car_count", "location")
    df["cae_z"] = zscore_by_group(df, "cae_error", "location")

    # Year-over-year location changes
    df = df.sort_values(["location", "year"])
    df["count_yoy_pct"] = df.groupby("location")["car_count"].pct_change() * 100
    df["cae_yoy_pct"] = df.groupby("location")["cae_error"].pct_change() * 100

    df["count_yoy_pct"] = df["count_yoy_pct"].replace([np.inf, -np.inf], np.nan).clip(-300, 300)
    df["cae_yoy_pct"] = df["cae_yoy_pct"].replace([np.inf, -np.inf], np.nan).clip(-300, 300)

    # Combined signal: YOLO primary, CAE secondary
    df["combined_z"] = 0.75 * df["count_z"].fillna(0) + 0.25 * df["cae_z"].fillna(0)

    # Merge financials by NAIP year
    fin_small = fin.rename(columns={"naip_year": "year"})
    df = df.merge(
        fin_small[["year", *FIN_TARGETS]],
        on="year",
        how="left",
    )

    # Aggregate all Costco sites into one company-year signal
    yearly = (
        df.groupby("year", as_index=False)
        .agg(
            mean_count=("car_count", "mean"),
            median_count=("car_count", "median"),
            mean_count_z=("count_z", "mean"),
            mean_cae_error=("cae_error", "mean"),
            mean_cae_z=("cae_z", "mean"),
            mean_combined_z=("combined_z", "mean"),
            mean_count_yoy_pct=("count_yoy_pct", "mean"),
            mean_cae_yoy_pct=("cae_yoy_pct", "mean"),
            n_locations=("location", "nunique"),
            total_revenue_yoy_pct=("total_revenue_yoy_pct", "first"),
            net_sales_yoy_pct=("net_sales_yoy_pct", "first"),
            net_income_yoy_pct=("net_income_yoy_pct", "first"),
            eps_yoy_pct=("eps_yoy_pct", "first"),
        )
    )

    yearly["signal_label"] = yearly["mean_combined_z"].apply(label_signal)

    signal_cols = [
        "mean_count_z",
        "mean_cae_z",
        "mean_combined_z",
        "mean_count_yoy_pct",
        "mean_cae_yoy_pct",
    ]

    metrics = {
        "main_target": "total_revenue_yoy_pct",
        "n_location_year_rows": int(len(df)),
        "n_years": int(yearly["year"].nunique()),
        "signals": {},
        "notes": {
            "count_z": "Per-location z-score of YOLO car count.",
            "cae_z": "Per-location z-score of CAE reconstruction error.",
            "combined_z": "0.75 * count_z + 0.25 * cae_z.",
            "financial_target": "Primary target is total_revenue_yoy_pct, not stock return.",
            "interpretation": (
                "YOLO estimates parking occupancy. CAE measures visual lot-state deviation. "
                "Correlation is exploratory because annual company revenue is affected by many non-visual factors."
            ),
        },
    }

    for signal in signal_cols:
        metrics["signals"][signal] = {}
        for target in FIN_TARGETS:
            metrics["signals"][signal][target] = corr_metrics(yearly[signal], yearly[target])
            metrics["signals"][signal][target]["directional_accuracy"] = direction_accuracy(
                yearly[signal],
                yearly[target],
            )

    df.to_csv(OUT_LOCATION_YEAR, index=False)
    yearly.to_csv(OUT_YEARLY_SIGNAL, index=False)

    with open(OUT_METRICS, "w") as f:
        json.dump(metrics, f, indent=2)

    print("=" * 70)
    print("STAGE 4 — SIGNAL RESULTS")
    print("=" * 70)
    print(f"Location-year rows : {len(df)}")
    print(f"Years              : {yearly['year'].min()}–{yearly['year'].max()}")
    print(f"Saved              : {OUT_LOCATION_YEAR}")
    print(f"Saved              : {OUT_YEARLY_SIGNAL}")
    print(f"Saved              : {OUT_METRICS}")
    print()
    print("Main target: total_revenue_yoy_pct")
    print("-" * 70)

    for signal in ["mean_count_z", "mean_cae_z", "mean_combined_z"]:
        m = metrics["signals"][signal]["total_revenue_yoy_pct"]
        print(
            f"{signal:18s} | n={m['n']} | "
            f"Pearson={m['pearson']} | Spearman={m['spearman']} | "
            f"DirAcc={m['directional_accuracy']}"
        )

    print("=" * 70)


if __name__ == "__main__":
    main()