"""
Phase 2 — Macro Feature Engineering
Composite Stress Index, rolling features, regime flags.
"""

import numpy as np
import pandas as pd


def build_macro_features(macro_df: pd.DataFrame) -> pd.DataFrame:
    """
    Input: wide-format macro DataFrame with columns:
      date, UNRATE, FEDFUNDS, CPIAUCSL, UMCSENT, PCE_GROWTH, MORTGAGE30US
    Returns: enriched DataFrame with rolling, YoY, stress index, regime flags.
    """
    df = macro_df.copy().sort_values("date").reset_index(drop=True)

    indicators = ["UNRATE", "FEDFUNDS", "CPIAUCSL", "UMCSENT", "PCE_GROWTH", "MORTGAGE30US"]

    # 3-month moving average
    for col in indicators:
        df[f"{col}_ma3"] = df[col].rolling(3, min_periods=1).mean().round(4)

    # YoY change (12-month difference)
    for col in indicators:
        df[f"{col}_yoy"] = (df[col] - df[col].shift(12)).round(4)

    # Composite Stress Index:
    # Normalize UNRATE, CPIAUCSL, FEDFUNDS to 0-100 scale, then weighted average
    # Weights: 0.40, 0.35, 0.25
    def min_max_scale(s):
        lo, hi = s.min(), s.max()
        return (s - lo) / (hi - lo + 1e-9) * 100

    unrate_norm   = min_max_scale(df["UNRATE"])
    cpi_norm      = min_max_scale(df["CPIAUCSL"])
    fedfunds_norm = min_max_scale(df["FEDFUNDS"])

    df["composite_stress_index"] = (
        0.40 * unrate_norm +
        0.35 * cpi_norm +
        0.25 * fedfunds_norm
    ).round(2)

    # Recession flag: stress index > 75th percentile
    p75 = df["composite_stress_index"].quantile(0.75)
    df["recession_flag"] = (df["composite_stress_index"] > p75).astype(int)

    # Rate environment flag
    df["rate_environment"] = pd.cut(
        df["FEDFUNDS"],
        bins=[-np.inf, 1.0, 4.0, np.inf],
        labels=["low", "rising", "high"]
    ).astype(str)

    # Rolling std (volatility) for key indicators
    for col in ["UNRATE", "FEDFUNDS", "CPIAUCSL"]:
        df[f"{col}_vol6"] = df[col].rolling(6, min_periods=2).std().round(4)

    # Consumer stress proxy: rising unemployment + falling sentiment
    df["consumer_stress_proxy"] = (
        0.5 * min_max_scale(df["UNRATE"]) +
        0.5 * min_max_scale(100 - df["UMCSENT"])
    ).round(2)

    return df


def merge_macro_to_portfolio(portfolio_monthly: pd.DataFrame,
                              macro_features: pd.DataFrame,
                              lags: list = [0, 1, 3, 6]) -> pd.DataFrame:
    """
    Merge macro features to portfolio monthly snapshots at various lags.
    lag=0: same month, lag=1: macro from 1 month prior, etc.
    """
    macro = macro_features.copy()
    macro["date"] = pd.to_datetime(macro["date"])

    macro_cols = [
        "UNRATE", "FEDFUNDS", "CPIAUCSL", "UMCSENT",
        "composite_stress_index", "recession_flag", "rate_environment",
        "consumer_stress_proxy",
    ]

    result = portfolio_monthly.copy()
    result["snapshot_month"] = pd.to_datetime(result["snapshot_month"])

    for lag in lags:
        macro_lag = macro[["date"] + macro_cols].copy()
        macro_lag["date"] = macro_lag["date"] + pd.DateOffset(months=lag)
        macro_lag = macro_lag.rename(
            columns={c: f"{c}_lag{lag}" for c in macro_cols}
        )
        result = result.merge(
            macro_lag, left_on="snapshot_month", right_on="date", how="left"
        ).drop(columns=["date"], errors="ignore")

    return result
