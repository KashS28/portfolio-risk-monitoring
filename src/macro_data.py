"""
Phase 2 — FRED Macroeconomic Data
Synthetic series calibrated to real 2020–2024 values.
"""

import numpy as np
import pandas as pd
from pathlib import Path

SEED = 42

def generate_macro_indicators(save=True):
    """
    Generate monthly macro indicators 2020-01 through 2024-12.
    Matches real historical trajectory of each series.
    Returns wide-format DataFrame (date as index, one column per indicator).
    """
    rng = np.random.default_rng(SEED)
    dates = pd.date_range("2020-01-01", "2024-12-01", freq="MS")
    n = len(dates)

    # UNRATE: 3.5% → spike 14.7% Apr2020 → recovery → 3.4% Jan2023 → 3.5-3.9% 2024
    unrate = np.array([
        3.5, 3.5, 4.4, 14.7, 13.3, 11.1, 10.2, 8.4, 7.9, 6.9, 6.7, 6.7,  # 2020
        6.4, 6.2, 6.0, 6.0,  5.8,  5.9,  5.4,  5.2, 4.8, 4.6, 4.2, 3.9,  # 2021
        4.0, 3.8, 3.6, 3.6,  3.6,  3.6,  3.5,  3.7, 3.5, 3.5, 3.7, 3.5,  # 2022
        3.4, 3.6, 3.5, 3.4,  3.4,  3.6,  3.5,  3.5, 3.8, 3.9, 3.7, 3.7,  # 2023
        3.7, 3.9, 3.8, 3.9,  4.0,  4.1,  4.3,  4.2, 4.1, 4.1, 4.2, 4.2,  # 2024
    ])
    unrate += rng.normal(0, 0.05, n)
    unrate = np.clip(unrate, 3.0, 15.0).round(2)

    # FEDFUNDS: 0.25% → 0.25% through 2021 → rapid hike 2022 → 5.25% mid-2023 → hold
    fedfunds = np.array([
        0.09, 0.07, 0.07, 0.05, 0.05, 0.08, 0.09, 0.10, 0.09, 0.09, 0.09, 0.09,  # 2020
        0.09, 0.08, 0.07, 0.07, 0.06, 0.07, 0.10, 0.09, 0.08, 0.08, 0.08, 0.08,  # 2021
        0.08, 0.08, 0.20, 0.33, 0.77, 1.21, 1.68, 2.33, 3.08, 3.78, 3.83, 4.10,  # 2022
        4.33, 4.57, 4.65, 4.83, 5.06, 5.08, 5.12, 5.25, 5.30, 5.33, 5.38, 5.40,  # 2023
        5.33, 5.33, 5.33, 5.33, 5.33, 5.25, 5.13, 5.00, 4.83, 4.58, 4.58, 4.33,  # 2024
    ])
    fedfunds += rng.normal(0, 0.03, n)
    fedfunds = np.clip(fedfunds, 0.0, 5.75).round(2)

    # CPI YoY %: 1.4% 2020 → peak 9.1% Jun2022 → decline ~3% 2024
    cpi = np.array([
        2.5, 2.3, 1.5, 0.3, 0.1, 0.6, 1.0, 1.3, 1.4, 1.2, 1.2, 1.4,  # 2020
        1.4, 1.7, 2.6, 4.2, 5.0, 5.4, 5.4, 5.3, 5.4, 6.2, 6.8, 7.0,  # 2021
        7.5, 7.9, 8.5, 8.3, 8.6, 9.1, 8.5, 8.3, 8.2, 8.2, 7.7, 6.5,  # 2022
        6.4, 6.0, 5.0, 4.9, 4.0, 3.0, 3.2, 3.7, 3.7, 3.2, 3.1, 3.4,  # 2023
        3.1, 3.2, 3.5, 3.4, 3.3, 3.0, 2.9, 2.5, 2.4, 2.6, 2.7, 2.9,  # 2024
    ])
    cpi += rng.normal(0, 0.1, n)
    cpi = np.clip(cpi, 0.0, 10.0).round(2)

    # Consumer Sentiment (UMCSENT): range 60-100
    umcsent_base = np.array([
        99.8, 101.0, 89.1, 71.8, 72.3, 78.1, 72.5, 74.1, 78.9, 81.8, 76.9, 80.7,  # 2020
        79.0, 76.8, 83.0, 88.3, 82.9, 85.5, 81.2, 70.3, 72.8, 71.7, 67.4, 70.6,  # 2021
        67.2, 62.8, 59.4, 65.2, 58.4, 50.0, 51.5, 55.1, 58.6, 59.9, 56.8, 59.7,  # 2022
        64.9, 66.4, 62.0, 63.5, 59.2, 64.4, 71.6, 69.5, 67.7, 63.8, 61.3, 69.7,  # 2023
        79.0, 76.9, 76.5, 77.2, 69.1, 65.6, 66.4, 67.9, 70.1, 68.9, 71.8, 74.0,  # 2024
    ])
    umcsent = np.clip(umcsent_base + rng.normal(0, 1.5, n), 45, 110).round(1)

    # Real PCE growth (monthly %)
    pce_growth = np.clip(rng.normal(0.3, 0.4, n), -2.0, 2.0).round(3)
    pce_growth[3] = -7.5   # April 2020 COVID shock
    pce_growth[4] = 8.4    # May 2020 rebound

    # Mortgage rate: proxy for credit tightening
    mortgage = np.array([
        3.62, 3.47, 3.50, 3.31, 3.23, 3.16, 3.02, 2.94, 2.89, 2.81, 2.72, 2.68,  # 2020
        2.65, 2.73, 3.08, 3.06, 2.94, 2.93, 2.87, 2.84, 2.88, 3.07, 3.07, 3.05,  # 2021
        3.45, 3.89, 4.42, 4.98, 5.27, 5.81, 5.54, 5.22, 6.11, 6.94, 6.81, 6.42,  # 2022
        6.09, 6.26, 6.54, 6.39, 6.43, 6.71, 6.81, 7.09, 7.20, 7.79, 7.44, 6.95,  # 2023
        6.64, 6.78, 6.82, 7.17, 7.06, 6.86, 6.72, 6.50, 6.08, 6.12, 6.78, 6.85,  # 2024
    ])
    mortgage += rng.normal(0, 0.05, n)
    mortgage = np.clip(mortgage, 2.5, 8.5).round(2)

    macro_df = pd.DataFrame({
        "date": dates,
        "UNRATE": unrate,
        "FEDFUNDS": fedfunds,
        "CPIAUCSL": cpi,
        "UMCSENT": umcsent,
        "PCE_GROWTH": pce_growth,
        "MORTGAGE30US": mortgage,
    })
    macro_df["date"] = pd.to_datetime(macro_df["date"])

    if save:
        out = Path("data/raw/macro_indicators.csv")
        out.parent.mkdir(parents=True, exist_ok=True)
        # Also save long format
        long = macro_df.melt(id_vars="date", var_name="indicator", value_name="value")
        indicator_names = {
            "UNRATE": "US Unemployment Rate (%)",
            "FEDFUNDS": "Federal Funds Rate (%)",
            "CPIAUCSL": "CPI YoY Inflation (%)",
            "UMCSENT": "Consumer Sentiment Index",
            "PCE_GROWTH": "Real PCE Growth (%)",
            "MORTGAGE30US": "30-Year Fixed Mortgage Rate (%)",
        }
        long["indicator_name"] = long["indicator"].map(indicator_names)
        long.to_csv(out, index=False)
        print(f"Saved macro indicators: {len(long)} rows → {out}")

    return macro_df


if __name__ == "__main__":
    df = generate_macro_indicators()
    print(df.tail(12).to_string())
