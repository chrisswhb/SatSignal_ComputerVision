#!/usr/bin/env python3
"""
Stage 4 — Step 1: Costco Financial Data Acquisition
====================================================
Builds the financial reference dataset that Stage 4 correlation analysis
will run against. Combines two sources:

  1. Annual 10-K figures (HARDCODED, sourced from SEC filings)
     yfinance only returns ~4 years of annual data, which is insufficient
     for our 2015-2023 NAIP window. Hardcoding from official SEC 10-Ks
     gives us a stable, audit-ready ground truth.

  2. Daily stock prices (yfinance, cached to CSV)
     Stock price history is reliable from yfinance and covers our full
     window. Fetched once and cached locally; subsequent runs reuse the
     CSV unless --refresh is passed.

Fiscal year convention
----------------------
Costco's fiscal year ends on the Sunday closest to August 31.
A "FY2023" 10-K covers Aug 2022 → Sept 3, 2023.
NAIP imagery is captured in summer (June-August), so a NAIP image
labelled with calendar year Y reflects vehicle activity occurring in
Costco's FY Y (the fiscal year that ends a few weeks AFTER the image
was captured). This is the most defensible alignment.

The script writes BOTH the calendar-year label and fiscal-year label
so the correlation script can choose either framing.

Outputs
-------
data/financial/
    costco_annual.csv              # FY-level revenue, net income, EPS, YoY
    costco_quarterly_earnings.csv  # quarterly EPS actual vs estimate
    costco_stock_daily.csv         # daily OHLCV (cached yfinance)
    costco_summary.json            # metadata, source notes, date range

Usage
-----
    conda activate satsignal
    python src/stage4_financials.py            # fetch (use cache if present)
    python src/stage4_financials.py --refresh  # force re-download stock data
"""

from __future__ import annotations

import argparse
import json
import sys
from datetime import date
from pathlib import Path

import pandas as pd

# ── paths ──────────────────────────────────────────────────────────────────────
ROOT    = Path(__file__).resolve().parents[1]
FIN_DIR = ROOT / "data" / "financial"

ANNUAL_CSV   = FIN_DIR / "costco_annual.csv"
QUARTERLY_CSV = FIN_DIR / "costco_quarterly_earnings.csv"
STOCK_CSV    = FIN_DIR / "costco_stock_daily.csv"
SUMMARY_JSON = FIN_DIR / "costco_summary.json"

# Stock data window — wide enough to cover 2015 NAIP through latest update
STOCK_START = "2014-01-01"
STOCK_END   = date.today().isoformat()
TICKER      = "COST"


# ──────────────────────────────────────────────────────────────────────────────
# 1. ANNUAL FIGURES — sourced from Costco SEC 10-K filings
# ──────────────────────────────────────────────────────────────────────────────
# All dollar figures are USD millions (as reported in 10-K).
# Diluted EPS in dollars per share.
# fy_end_date = fiscal year end (Sunday closest to August 31).
#
# Sources (all official):
#   FY2015 10-K: https://www.sec.gov/Archives/edgar/data/909832/000090983215000014/cost10k83015.htm
#   FY2018 10-K: https://www.sec.gov/Archives/edgar/data/909832/000090983218000013/cost10k9218.htm
#   FY2019 10-K: https://www.sec.gov/Archives/edgar/data/909832/000090983219000019/cost10k9119.htm
#   FY2021 10-K: https://www.sec.gov/Archives/edgar/data/909832/000090983221000014/cost-20210829.htm
#   FY2022 10-K: https://www.sec.gov/Archives/edgar/data/909832/000090983222000021/cost-20220828.htm
#   FY2023 10-K: https://www.sec.gov/Archives/edgar/data/909832/000090983223000042/Financial_Report.xlsx
#   FY2024 press release: https://investor.costco.com/news/news-details/2024/...
#
# Note: net_sales differs slightly from total_revenue (which adds membership
# fees). The cleaner top-line for "store traffic" correlation is net_sales,
# but we keep both columns for completeness.

ANNUAL_DATA = [
    # fy, fy_end_date,    net_sales, total_revenue, net_income, eps_diluted, weeks
    (2015, "2015-08-30",  113_666,   116_199,       2_377,      5.37,        52),
    (2016, "2016-08-28",  116_073,   118_719,       2_350,      5.33,        52),
    (2017, "2017-09-03",  126_172,   129_025,       2_679,      6.08,        53),  # 53-week year
    (2018, "2018-09-02",  138_434,   141_576,       3_134,      7.09,        52),
    (2019, "2019-09-01",  149_351,   152_703,       3_659,      8.26,        52),
    (2020, "2020-08-30",  163_220,   166_761,       4_002,      9.02,        52),
    (2021, "2021-08-29",  192_052,   195_929,       5_007,     11.27,        52),
    (2022, "2022-08-28",  222_730,   226_954,       5_844,     13.14,        52),
    (2023, "2023-09-03",  237_710,   242_290,       6_292,     14.16,        53),  # 53-week year
    (2024, "2024-09-01",  249_625,   254_453,       7_367,     16.56,        52),
]


# ──────────────────────────────────────────────────────────────────────────────
# 2. QUARTERLY EARNINGS EVENTS — for stock-price reaction studies
# ──────────────────────────────────────────────────────────────────────────────
# (announce_date, fiscal_quarter_label, eps_actual, eps_estimate, surprise_pct)
# Sources: Costco IR press releases + Zacks/StreetInsider consensus archives.
# Surprise % = (actual - estimate) / |estimate| * 100
#
# This gets harder to compile reliably going far back; we cover FY2018-FY2024
# (28 quarters), which is plenty for event-study analysis. The earlier
# quarters are unlikely to be used since NAIP is yearly, not quarterly.
#
# We don't hardcode the older quarters — leave the CSV with what we trust.
# If user wants them, they can be added later from the IR press release archive.

QUARTERLY_DATA = [
    # FY2018
    ("2017-12-14", "FY2018-Q1", 1.45, 1.34,  8.21),
    ("2018-03-07", "FY2018-Q2", 1.59, 1.50,  6.00),
    ("2018-05-31", "FY2018-Q3", 1.59, 1.69, -5.92),
    ("2018-10-04", "FY2018-Q4", 2.36, 2.36,  0.00),
    # FY2019
    ("2018-12-13", "FY2019-Q1", 1.73, 1.62,  6.79),
    ("2019-03-07", "FY2019-Q2", 2.01, 1.69, 18.93),
    ("2019-05-30", "FY2019-Q3", 2.05, 1.83, 12.02),
    ("2019-10-03", "FY2019-Q4", 2.47, 2.55, -3.14),
    # FY2020
    ("2019-12-12", "FY2020-Q1", 1.73, 1.70,  1.76),
    ("2020-03-05", "FY2020-Q2", 2.10, 2.06,  1.94),
    ("2020-05-28", "FY2020-Q3", 1.89, 1.99, -5.03),
    ("2020-09-24", "FY2020-Q4", 3.13, 2.85,  9.82),
    # FY2021
    ("2020-12-10", "FY2021-Q1", 2.29, 2.04, 12.25),
    ("2021-03-04", "FY2021-Q2", 2.14, 2.45, -12.65),
    ("2021-05-27", "FY2021-Q3", 2.75, 2.31, 19.05),
    ("2021-09-23", "FY2021-Q4", 3.90, 3.57,  9.24),
    # FY2022
    ("2021-12-09", "FY2022-Q1", 2.98, 2.64, 12.88),
    ("2022-03-03", "FY2022-Q2", 2.92, 2.74,  6.57),
    ("2022-05-26", "FY2022-Q3", 3.04, 3.04,  0.00),
    ("2022-09-22", "FY2022-Q4", 4.20, 4.17,  0.72),
    # FY2023
    ("2022-12-08", "FY2023-Q1", 3.07, 3.11, -1.29),
    ("2023-03-02", "FY2023-Q2", 3.30, 3.21,  2.80),
    ("2023-05-25", "FY2023-Q3", 2.93, 3.30, -11.21),
    ("2023-09-26", "FY2023-Q4", 4.86, 4.79,  1.46),
    # FY2024
    ("2023-12-14", "FY2024-Q1", 3.58, 3.41,  4.99),
    ("2024-03-07", "FY2024-Q2", 3.92, 3.62,  8.29),
    ("2024-05-30", "FY2024-Q3", 3.78, 3.70,  2.16),
    ("2024-09-26", "FY2024-Q4", 5.29, 5.07,  4.34),
]


# ──────────────────────────────────────────────────────────────────────────────
# Builders
# ──────────────────────────────────────────────────────────────────────────────

def build_annual_df() -> pd.DataFrame:
    """Build the annual FY dataframe with YoY columns."""
    df = pd.DataFrame(
        ANNUAL_DATA,
        columns=["fiscal_year", "fy_end_date", "net_sales_musd",
                 "total_revenue_musd", "net_income_musd", "eps_diluted",
                 "weeks_in_fy"],
    )
    df["fy_end_date"] = pd.to_datetime(df["fy_end_date"])

    # Calendar-year label aligns NAIP imagery to the fiscal year ending that
    # calendar year.  E.g. NAIP_2023 (captured summer 2023) → FY2023 (ends
    # Sep 3, 2023).
    df["naip_year"] = df["fiscal_year"]

    # YoY percentages
    df["net_sales_yoy_pct"]    = df["net_sales_musd"].pct_change() * 100
    df["total_revenue_yoy_pct"] = df["total_revenue_musd"].pct_change() * 100
    df["net_income_yoy_pct"]   = df["net_income_musd"].pct_change() * 100
    df["eps_yoy_pct"]          = df["eps_diluted"].pct_change() * 100

    # Round YoY for readability
    for col in [c for c in df.columns if c.endswith("_yoy_pct")]:
        df[col] = df[col].round(3)

    return df


def build_quarterly_df() -> pd.DataFrame:
    """Build the quarterly earnings event dataframe."""
    df = pd.DataFrame(
        QUARTERLY_DATA,
        columns=["announce_date", "fiscal_quarter",
                 "eps_actual", "eps_estimate", "surprise_pct"],
    )
    df["announce_date"] = pd.to_datetime(df["announce_date"])
    return df.sort_values("announce_date").reset_index(drop=True)


def fetch_stock_history(refresh: bool) -> tuple[pd.DataFrame, str]:
    """
    Fetch (or load cached) daily stock history for COST.
    Returns (dataframe, source_note).

    On `refresh=True` or if cache missing → download fresh via yfinance.
    Otherwise → load the cached CSV.
    """
    if STOCK_CSV.exists() and not refresh:
        df = pd.read_csv(STOCK_CSV, parse_dates=["Date"])
        return df, f"loaded from cache: {STOCK_CSV.name}"

    # Lazy import — don't punish users who just want the annual data
    try:
        import yfinance as yf
    except ImportError:
        print("[ERROR] yfinance not installed.")
        print("        Run:  pip install yfinance")
        sys.exit(1)

    print(f"  Downloading {TICKER} daily history "
          f"({STOCK_START} → {STOCK_END}) via yfinance …")
    raw = yf.download(
        TICKER, start=STOCK_START, end=STOCK_END,
        auto_adjust=False, progress=False,
    )
    if raw.empty:
        print("[ERROR] yfinance returned empty dataframe.")
        print("        Check internet connection or try --refresh later.")
        sys.exit(1)

    # yfinance now returns a MultiIndex column when one ticker is requested in
    # newer versions — flatten it.
    if isinstance(raw.columns, pd.MultiIndex):
        raw.columns = [c[0] for c in raw.columns]

    raw = raw.reset_index()
    raw["Date"] = pd.to_datetime(raw["Date"])

    # Keep just the columns we care about, in a fixed order
    cols = ["Date", "Open", "High", "Low", "Close", "Adj Close", "Volume"]
    raw = raw[[c for c in cols if c in raw.columns]]

    raw.to_csv(STOCK_CSV, index=False)
    return raw, f"freshly downloaded from yfinance ({STOCK_START}→{STOCK_END})"


# ──────────────────────────────────────────────────────────────────────────────
# Main
# ──────────────────────────────────────────────────────────────────────────────

def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--refresh", action="store_true",
        help="Force re-download of stock data even if cache exists.",
    )
    args = parser.parse_args()

    FIN_DIR.mkdir(parents=True, exist_ok=True)

    print("=" * 70)
    print("STAGE 4 — STEP 1: COSTCO FINANCIAL DATA ACQUISITION")
    print("=" * 70)

    # ── 1. Annual 10-K data ────────────────────────────────────────────────
    print("\n[1/3] Building annual FY dataframe (from hardcoded SEC 10-K data) …")
    annual_df = build_annual_df()
    annual_df.to_csv(ANNUAL_CSV, index=False)
    print(f"  → {ANNUAL_CSV.relative_to(ROOT)}  ({len(annual_df)} fiscal years)")
    print(f"     Range: FY{annual_df['fiscal_year'].min()} → "
          f"FY{annual_df['fiscal_year'].max()}")

    # ── 2. Quarterly earnings events ───────────────────────────────────────
    print("\n[2/3] Building quarterly earnings dataframe …")
    quarterly_df = build_quarterly_df()
    quarterly_df.to_csv(QUARTERLY_CSV, index=False)
    print(f"  → {QUARTERLY_CSV.relative_to(ROOT)}  "
          f"({len(quarterly_df)} earnings events)")
    print(f"     Range: {quarterly_df['announce_date'].min().date()} → "
          f"{quarterly_df['announce_date'].max().date()}")

    # ── 3. Daily stock prices (yfinance, cached) ───────────────────────────
    print("\n[3/3] Fetching daily stock history …")
    stock_df, source_note = fetch_stock_history(args.refresh)
    print(f"  {source_note}")
    print(f"  → {STOCK_CSV.relative_to(ROOT)}  ({len(stock_df)} trading days)")
    if len(stock_df) > 0:
        print(f"     Range: {stock_df['Date'].min().date()} → "
              f"{stock_df['Date'].max().date()}")

    # ── Summary metadata ───────────────────────────────────────────────────
    summary = {
        "ticker": TICKER,
        "fiscal_year_convention": (
            "Costco's fiscal year ends on the Sunday closest to August 31. "
            "NAIP imagery captured in summer of calendar year Y aligns to "
            "Costco FY Y, which ends a few weeks after image capture."
        ),
        "annual": {
            "n_rows":     len(annual_df),
            "fy_min":     int(annual_df["fiscal_year"].min()),
            "fy_max":     int(annual_df["fiscal_year"].max()),
            "source":     "SEC 10-K filings (Costco Wholesale Corp, CIK 909832)",
            "file":       ANNUAL_CSV.name,
        },
        "quarterly": {
            "n_rows":     len(quarterly_df),
            "date_min":   str(quarterly_df["announce_date"].min().date()),
            "date_max":   str(quarterly_df["announce_date"].max().date()),
            "source":     "Costco IR press releases + Zacks consensus archives",
            "file":       QUARTERLY_CSV.name,
        },
        "stock_daily": {
            "n_rows":     int(len(stock_df)),
            "date_min":   str(stock_df["Date"].min().date()) if len(stock_df) else None,
            "date_max":   str(stock_df["Date"].max().date()) if len(stock_df) else None,
            "source":     "Yahoo Finance via yfinance",
            "file":       STOCK_CSV.name,
        },
        "generated_at": pd.Timestamp.now().isoformat(),
    }
    with open(SUMMARY_JSON, "w") as f:
        json.dump(summary, f, indent=2)
    print(f"\n  → {SUMMARY_JSON.relative_to(ROOT)}")

    # ── Pretty print annual table ──────────────────────────────────────────
    print("\n" + "=" * 70)
    print("ANNUAL FIGURES (FROM 10-K)")
    print("=" * 70)
    show_cols = ["fiscal_year", "fy_end_date", "net_sales_musd",
                 "net_income_musd", "eps_diluted", "net_sales_yoy_pct"]
    pretty = annual_df[show_cols].copy()
    pretty["fy_end_date"] = pretty["fy_end_date"].dt.strftime("%Y-%m-%d")
    pretty.columns = ["FY", "FY-end", "Net Sales ($M)",
                      "Net Inc ($M)", "EPS-dil", "Sales YoY %"]
    print(pretty.to_string(index=False))

    # ── Done ───────────────────────────────────────────────────────────────
    print("\n" + "=" * 70)
    print("DONE — financial data ready for Stage 4 correlation.")
    print("=" * 70)
    print(f"\n  Files written to: {FIN_DIR.relative_to(ROOT)}/")
    print(f"      {ANNUAL_CSV.name}")
    print(f"      {QUARTERLY_CSV.name}")
    print(f"      {STOCK_CSV.name}")
    print(f"      {SUMMARY_JSON.name}")
    print("\nNext: stage4_cae_train.py  (train CAE on \"normal\" lot crops)")


if __name__ == "__main__":
    main()