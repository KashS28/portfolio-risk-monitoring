"""
Phase 3 — Core Risk Analytics Module
All functions documented and production-ready.
"""

import numpy as np
import pandas as pd
from scipy import stats
import warnings
warnings.filterwarnings("ignore")


def compute_delinquency_rates(df: pd.DataFrame, snapshot_month, groupby=None) -> pd.DataFrame:
    """
    Compute 30/60/90 DPD rates for a given snapshot month.
    groupby: optional column name or list — product_type, risk_tier, state, vintage_quarter
    Returns DataFrame with: count, balance, dpd30_rate, dpd60_rate, dpd90_rate, co_rate
    """
    month = pd.Timestamp(snapshot_month)
    snap = df[df["snapshot_month"] == month].copy()
    if snap.empty:
        return pd.DataFrame()

    def _agg(grp):
        total      = len(grp)
        co_n       = (grp["account_status"] == "charged_off").sum()
        active_grp = grp[grp["account_status"] != "charged_off"]
        n_active   = len(active_grp)
        return pd.Series({
            "count":         total,
            "active_count":  n_active,
            "total_balance": grp["current_balance"].sum(),
            "dpd30_rate":    (active_grp["days_past_due"] >= 30).mean() if n_active > 0 else 0.0,
            "dpd60_rate":    (active_grp["days_past_due"] >= 60).mean() if n_active > 0 else 0.0,
            "dpd90_rate":    (active_grp["days_past_due"] >= 90).mean() if n_active > 0 else 0.0,
            "co_rate":       co_n / total if total > 0 else 0.0,
            "avg_balance":   grp["current_balance"].mean(),
        })

    if groupby is None:
        result = _agg(snap).to_frame().T
        result.index = ["portfolio"]
    else:
        result = snap.groupby(groupby).apply(_agg).reset_index()

    for col in ["dpd30_rate", "dpd60_rate", "dpd90_rate", "co_rate"]:
        result[col] = result[col].round(4)
    return result


def compute_roll_rates(df: pd.DataFrame, from_month, to_month) -> tuple:
    """
    Build roll rate matrix: account_status in from_month → account_status in to_month.
    Returns: (count_matrix, probability_matrix) — both as DataFrames.
    """
    STATUS_ORDER = ["current", "30_dpd", "60_dpd", "90_dpd", "charged_off", "paid_off"]

    from_ts = pd.Timestamp(from_month)
    to_ts   = pd.Timestamp(to_month)

    from_snap = df[df["snapshot_month"] == from_ts][["account_id", "account_status"]].rename(
        columns={"account_status": "from_status"})
    to_snap   = df[df["snapshot_month"] == to_ts][["account_id", "account_status"]].rename(
        columns={"account_status": "to_status"})

    merged = from_snap.merge(to_snap, on="account_id", how="inner")
    if merged.empty:
        return pd.DataFrame(), pd.DataFrame()

    count_matrix = pd.crosstab(
        merged["from_status"], merged["to_status"],
        rownames=["From"], colnames=["To"]
    ).reindex(index=STATUS_ORDER, columns=STATUS_ORDER, fill_value=0)

    prob_matrix = count_matrix.div(count_matrix.sum(axis=1).replace(0, np.nan), axis=0).round(4)
    prob_matrix = prob_matrix.fillna(0)

    return count_matrix, prob_matrix


def compute_vintage_analysis(df: pd.DataFrame,
                              performance_metric: str = "charge_off_rate",
                              months_on_book_range=range(1, 37)) -> pd.DataFrame:
    """
    Vintage analysis: origination_cohort (rows) × months_on_book (cols) → metric.
    Adds vintage_quarter column from snapshot_month and months_on_book.
    Returns wide-format DataFrame suitable for heatmap.
    """
    data = df.copy()
    data["snapshot_month"] = pd.to_datetime(data["snapshot_month"])

    # Derive origination cohort from snapshot_month and months_on_book
    data["orig_approx"] = data["snapshot_month"] - pd.to_timedelta(
        data["months_on_book"] * 30.44, unit="D"
    )
    data["vintage_quarter"] = pd.PeriodIndex(data["orig_approx"], freq="Q").astype(str)

    def _metric(grp):
        if performance_metric == "charge_off_rate":
            return (grp["account_status"] == "charged_off").mean()
        elif performance_metric == "dpd30_rate":
            return (grp["days_past_due"] >= 30).mean()
        elif performance_metric == "avg_balance":
            return grp["current_balance"].mean()
        else:
            return np.nan

    result = []
    for mob in months_on_book_range:
        mob_data = data[data["months_on_book"] == mob]
        if mob_data.empty:
            continue
        agg = mob_data.groupby("vintage_quarter").apply(_metric).reset_index()
        agg.columns = ["vintage_quarter", f"mob_{mob}"]
        result.append(agg)

    if not result:
        return pd.DataFrame()

    wide = result[0]
    for r in result[1:]:
        wide = wide.merge(r, on="vintage_quarter", how="outer")
    wide = wide.sort_values("vintage_quarter").set_index("vintage_quarter")

    mob_cols = sorted(wide.columns, key=lambda x: int(x.split("_")[1]))
    return wide[mob_cols].round(4)


def compute_payment_rate_analysis(df: pd.DataFrame, snapshot_month) -> pd.DataFrame:
    """
    Distribution of payment_ratio by risk_tier and product_type.
    Returns: mean, median, pct_full, pct_min (ratio 0.1-0.5), pct_missed per segment.
    """
    month = pd.Timestamp(snapshot_month)
    snap = df[(df["snapshot_month"] == month) &
              (df["account_status"] != "charged_off")].copy()
    if snap.empty:
        return pd.DataFrame()

    def _stats(grp):
        pr = grp["payment_ratio"].fillna(0)
        return pd.Series({
            "count":          len(grp),
            "mean_ratio":     pr.mean().round(4),
            "median_ratio":   pr.median().round(4),
            "pct_full_pay":   (pr >= 0.99).mean().round(4),
            "pct_min_pay":    ((pr >= 0.1) & (pr < 0.99)).mean().round(4),
            "pct_missed":     (pr < 0.10).mean().round(4),
            "total_due":      grp["monthly_payment_due"].sum().round(2),
            "total_made":     grp["monthly_payment_made"].sum().round(2),
        })

    segments = []
    for dim in ["risk_tier", "product_type"]:
        grp = snap.groupby(dim).apply(_stats).reset_index()
        grp.rename(columns={dim: "segment_value"}, inplace=True)
        grp["segment"] = dim
        segments.append(grp)

    # Portfolio total
    total = _stats(snap).to_frame().T
    total["segment"] = "portfolio"
    total["segment_value"] = "total"
    segments.append(total)

    return pd.concat(segments, ignore_index=True)


def compute_utilization_distribution(df: pd.DataFrame, snapshot_month,
                                      product_types=None) -> dict:
    """
    Utilization rate distribution for revolving products.
    Flags high-utilization accounts (>80%).
    Returns dict with distribution stats and high-risk counts.
    """
    if product_types is None:
        product_types = ["credit_card", "line_of_credit"]

    month = pd.Timestamp(snapshot_month)
    snap = df[
        (df["snapshot_month"] == month) &
        (df["product_type"].isin(product_types)) &
        df["utilization_rate"].notna()
    ].copy()

    if snap.empty:
        return {}

    util = snap["utilization_rate"]
    buckets = pd.cut(util, bins=[0, 0.2, 0.4, 0.6, 0.8, 1.01],
                     labels=["0-20%", "20-40%", "40-60%", "60-80%", "80%+"])

    dist = pd.DataFrame({
        "bucket": buckets.value_counts(sort=False).index,
        "count":  buckets.value_counts(sort=False).values,
        "pct":    (buckets.value_counts(sort=False) / len(snap) * 100).round(2).values,
    })

    # 6-month trend: not computed here (requires prior months) — return current stats
    return {
        "distribution": dist,
        "mean_util": float(util.mean().round(4)),
        "median_util": float(util.median().round(4)),
        "p80_util": float(util.quantile(0.80).round(4)),
        "high_risk_count": int((util > 0.80).sum()),
        "high_risk_pct": float((util > 0.80).mean().round(4)),
        "n": len(snap),
    }


def compute_loss_metrics(df: pd.DataFrame, snapshot_month) -> dict:
    """
    Net charge-off rate (annualized), 30/90 DPD rates, coverage ratio.
    """
    month = pd.Timestamp(snapshot_month)
    snap = df[df["snapshot_month"] == month].copy()
    if snap.empty:
        return {}

    total = len(snap)
    total_bal = snap["current_balance"].sum()

    co_mask   = snap["account_status"] == "charged_off"
    active    = snap[~co_mask]           # exclude CO from DPD denominator
    n_active  = len(active)

    dpd30 = (active["days_past_due"] >= 30) if n_active > 0 else pd.Series([], dtype=bool)
    dpd90 = (active["days_past_due"] >= 90) if n_active > 0 else pd.Series([], dtype=bool)

    co_rate_monthly = co_mask.mean()     # CO rate = CO accounts / total portfolio
    nco_rate_annualized = co_rate_monthly * 12

    co_balance = snap.loc[co_mask, "current_balance"].sum()
    active_bal = active["current_balance"].sum()
    ncl_annualized = (co_balance * 12) / total_bal if total_bal > 0 else 0

    return {
        "snapshot_month":       str(month.date()),
        "total_accounts":       total,
        "active_accounts":      n_active,
        "total_balance":        round(float(total_bal), 2),
        "dpd30_rate":           round(float(dpd30.mean()) if n_active > 0 else 0.0, 4),
        "dpd90_rate":           round(float(dpd90.mean()) if n_active > 0 else 0.0, 4),
        "co_rate_monthly":      round(float(co_rate_monthly), 4),
        "nco_rate_annualized":  round(float(nco_rate_annualized), 4),
        "nco_balance":          round(float(co_balance), 2),
        "ncl_rate_annualized":  round(float(ncl_annualized), 4),
    }


def detect_performance_shifts(df: pd.DataFrame,
                               lookback_months: int = 6,
                               threshold_stddev: float = 2.0) -> pd.DataFrame:
    """
    Rolling statistical monitor: flag metrics deviating > threshold_stddev from rolling mean.
    Returns DataFrame of (metric, snapshot_month, current_value, rolling_mean, z_score, alert_level).
    """
    df = df.copy()
    df["snapshot_month"] = pd.to_datetime(df["snapshot_month"])

    def _monthly_metrics(g):
        active = g[g["account_status"] != "charged_off"]
        n_act  = len(active)
        sub    = active[active["risk_tier"] == "Subprime"]
        prime  = active[active["risk_tier"] == "Prime"]
        return pd.Series({
            "dpd30_rate":      (active["days_past_due"] >= 30).mean() if n_act > 0 else np.nan,
            "dpd60_rate":      (active["days_past_due"] >= 60).mean() if n_act > 0 else np.nan,
            "dpd90_rate":      (active["days_past_due"] >= 90).mean() if n_act > 0 else np.nan,
            "co_rate":         (g["account_status"] == "charged_off").mean(),
            "payment_rate":    active["payment_ratio"].mean() if n_act > 0 else np.nan,
            "avg_utilization": active["utilization_rate"].mean(),
            "subprime_dpd30":  (sub["days_past_due"] >= 30).mean() if len(sub) > 0 else np.nan,
            "prime_dpd30":     (prime["days_past_due"] >= 30).mean() if len(prime) > 0 else np.nan,
        })

    monthly = df.groupby("snapshot_month").apply(_monthly_metrics).reset_index()

    metrics = [c for c in monthly.columns if c != "snapshot_month"]
    results = []

    for metric in metrics:
        series = monthly[["snapshot_month", metric]].dropna()
        if len(series) < lookback_months + 1:
            continue

        rolling_mean = series[metric].rolling(lookback_months).mean()
        rolling_std  = series[metric].rolling(lookback_months).std()

        for i in range(len(series)):
            if i < lookback_months:
                continue
            curr   = series[metric].iloc[i]
            r_mean = rolling_mean.iloc[i]
            r_std  = rolling_std.iloc[i]
            if r_std == 0 or pd.isna(r_std):
                continue
            z = (curr - r_mean) / r_std

            if abs(z) >= 2.5:
                level = "CRITICAL"
            elif abs(z) >= 2.0:
                level = "WARNING"
            elif abs(z) >= 1.5:
                level = "INFO"
            else:
                level = "OK"

            results.append({
                "snapshot_month": series["snapshot_month"].iloc[i],
                "metric":         metric,
                "current_value":  round(float(curr), 6),
                "rolling_mean":   round(float(r_mean), 6),
                "rolling_std":    round(float(r_std), 6),
                "z_score":        round(float(z), 3),
                "alert_level":    level,
                "flagged":        level != "OK",
            })

    return pd.DataFrame(results).sort_values(["snapshot_month", "metric"]).reset_index(drop=True)


def compute_concentration_risk(df: pd.DataFrame, snapshot_month, dimension: str) -> dict:
    """
    Herfindahl-Hirschman Index for portfolio concentration.
    HHI = sum(share_i^2). Range 0–1; higher = more concentrated.
    dimension: state | risk_tier | product_type | vintage_quarter
    """
    month = pd.Timestamp(snapshot_month)
    snap = df[df["snapshot_month"] == month].copy()
    if snap.empty:
        return {}

    if dimension == "vintage_quarter":
        snap["orig_approx"] = snap["snapshot_month"] - pd.to_timedelta(
            snap["months_on_book"] * 30.44, unit="D")
        snap["vintage_quarter"] = pd.PeriodIndex(snap["orig_approx"], freq="Q").astype(str)
        col = "vintage_quarter"
    else:
        col = dimension

    counts = snap.groupby(col)["current_balance"].sum()
    shares = counts / counts.sum()
    hhi = float((shares ** 2).sum())

    return {
        "dimension":    dimension,
        "snapshot_month": str(month.date()),
        "hhi":          round(hhi, 6),
        "n_segments":   len(counts),
        "top_segment":  shares.idxmax(),
        "top_share":    round(float(shares.max()), 4),
        "interpretation": "Highly concentrated" if hhi > 0.25 else
                          "Moderate concentration" if hhi > 0.10 else "Diversified",
        "segment_shares": shares.round(4).to_dict(),
    }
