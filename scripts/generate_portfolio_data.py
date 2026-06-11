"""
Phase 1 — Portfolio Data Generation
200,000 accounts × 36 monthly snapshots = ~7.2M rows.
Seed=42 for full reproducibility.
"""

import numpy as np
import pandas as pd
from pathlib import Path
import warnings
warnings.filterwarnings("ignore")

SEED = 42
N_ACCOUNTS = 200_000
START_DATE = pd.Timestamp("2020-01-01")
END_DATE = pd.Timestamp("2023-12-31")
SNAPSHOT_MONTHS = pd.date_range("2021-01-01", "2023-12-01", freq="MS")  # 36 months
RATE_HIKE_START = pd.Timestamp("2022-06-01")
RATE_HIKE_END   = pd.Timestamp("2023-01-01")

rng = np.random.default_rng(SEED)


# ─────────────────────────────────────────────────────────────────────────────
# Helpers
# ─────────────────────────────────────────────────────────────────────────────

def lognormal_clamped(mean, std, lo, hi, n, rng):
    sig2 = np.log(1 + (std / mean) ** 2)
    mu   = np.log(mean) - sig2 / 2
    return np.clip(rng.lognormal(mu, np.sqrt(sig2), n), lo, hi)


def interest_rate_from_tier_date(risk_tier, orig_date):
    base = np.where(risk_tier == "Prime", 0.12,
           np.where(risk_tier == "Near-Prime", 0.18, 0.26))
    # Rising rate environment adds ~2% after mid-2022
    rate_add = np.where(orig_date >= np.datetime64("2022-06-01"), 0.02, 0.0)
    noise = rng.normal(0, 0.01, len(risk_tier))
    return np.clip(base + rate_add + noise, 0.06, 0.36).round(4)


# ─────────────────────────────────────────────────────────────────────────────
# Phase 1A — Account-level table
# ─────────────────────────────────────────────────────────────────────────────

def generate_accounts():
    n = N_ACCOUNTS

    account_id = [f"ACC-{i:08d}" for i in range(1, n + 1)]

    orig_days = (END_DATE - START_DATE).days
    orig_offsets = rng.integers(0, orig_days + 1, n)
    origination_date = START_DATE + pd.to_timedelta(orig_offsets, unit="D")

    product_type = rng.choice(
        ["personal_loan", "credit_card", "line_of_credit"],
        n, p=[0.50, 0.35, 0.15]
    )

    original_balance = lognormal_clamped(10000, 7000, 1000, 35000, n, rng).astype(int)

    # credit_limit only for cards/LOC
    limit_mult = rng.uniform(1.2, 2.5, n)
    credit_limit = np.where(
        np.isin(product_type, ["credit_card", "line_of_credit"]),
        (original_balance * limit_mult).astype(int),
        np.nan
    )

    credit_score_orig = np.clip(rng.normal(645, 75, n), 300, 850).astype(int)

    # Random walk from origination score, revert to mean 645
    drift = rng.normal(-2, 8, n)   # slight negative drift → deterioration
    current_score = np.clip(credit_score_orig + drift * 6, 300, 850).astype(int)

    annual_income = lognormal_clamped(58000, 32000, 15000, 300000, n, rng).astype(int)

    states = [
        "CA","TX","FL","NY","PA","IL","OH","GA","NC","MI",
        "NJ","VA","WA","AZ","MA","TN","IN","MO","MD","WI",
        "CO","MN","SC","AL","LA","KY","OR","OK","CT","UT",
        "IA","NV","AR","MS","KS","NM","NE","WV","ID","HI",
        "NH","ME","MT","RI","DE","SD","ND","AK","VT","WY",
    ]
    state_pop = np.array([39,30,22,20,13,13,12,11,11,10,9,9,8,8,7,7,7,6,6,6,
                          6,6,5,5,5,5,4,4,4,3,3,3,3,3,3,2,2,2,2,1,
                          1,1,1,1,1,1,1,1,1,1], dtype=float)
    state_w = state_pop / state_pop.sum()
    state = rng.choice(states, n, p=state_w)

    risk_tier = np.where(current_score > 720, "Prime",
                np.where(current_score >= 660, "Near-Prime", "Subprime"))

    orig_date_arr = origination_date.values
    interest_rate = interest_rate_from_tier_date(risk_tier, orig_date_arr)

    # Monthly payment (personal_loan only uses amortizing formula; cards use min payment)
    term_months = np.where(product_type == "personal_loan",
                           rng.choice([24, 36, 48, 60], n, p=[0.1, 0.45, 0.3, 0.15]),
                           np.full(n, 36))
    r = interest_rate / 12
    pmt = np.where(
        r > 0,
        original_balance * r * (1 + r)**term_months / ((1 + r)**term_months - 1),
        original_balance / term_months
    )
    monthly_payment_due = np.clip(pmt, 25, 2000).round(2)

    # payment_behavior_score: correlated with credit score
    pbs_raw = (current_score - 300) / 550 * 9 + 1 + rng.normal(0, 1, n)
    payment_behavior_score = np.clip(pbs_raw, 1, 10).round(1)

    # months_on_book at end of dataset (Dec 2023)
    ref_date = pd.Timestamp("2023-12-31")
    months_on_book = ((ref_date - origination_date) / pd.Timedelta(days=30.44)).astype(int)
    months_on_book = np.clip(months_on_book, 1, 48)

    # account_status — driven by credit risk factors
    score_norm = (current_score - 645) / 75
    inc_norm   = (np.log1p(annual_income) - np.log1p(58000)) / 0.5
    logit_default = -2.2 - 1.5*score_norm - 0.4*inc_norm + rng.normal(0, 0.4, n)
    p_bad = 1 / (1 + np.exp(-logit_default))

    u = rng.uniform(0, 1, n)
    status = np.where(u < p_bad * 0.10, "charged_off",
             np.where(u < p_bad * 0.18, "90_dpd",
             np.where(u < p_bad * 0.28, "60_dpd",
             np.where(u < p_bad * 0.40, "30_dpd",
             np.where(u < 0.04 + (1 - p_bad) * 0.06, "paid_off",
             "current")))))

    ever_90 = (np.isin(status, ["90_dpd","charged_off"]) | (rng.uniform(0,1,n) < 0.05)).astype(int)
    ever_30 = np.maximum(ever_90, (np.isin(status, ["30_dpd","60_dpd"]) | (rng.uniform(0,1,n) < 0.12)).astype(int))

    # current_balance: fraction of original remaining
    balance_frac = np.where(status == "charged_off", rng.uniform(0.3, 0.8, n),
                   np.where(status == "paid_off",     0.0,
                   np.clip(rng.beta(3, 2, n), 0.1, 0.99)))
    current_balance = (original_balance * balance_frac).astype(int)

    utilization_rate = np.where(
        np.isin(product_type, ["credit_card","line_of_credit"]),
        np.clip(current_balance / np.where(credit_limit > 0, credit_limit, 1), 0.01, 0.99).round(4),
        np.nan
    )

    df = pd.DataFrame({
        "account_id": account_id,
        "origination_date": origination_date,
        "product_type": product_type,
        "original_balance": original_balance,
        "current_balance": current_balance,
        "credit_limit": credit_limit,
        "credit_score_at_origination": credit_score_orig,
        "current_credit_score": current_score,
        "annual_income": annual_income,
        "state": state,
        "risk_tier": risk_tier,
        "interest_rate": interest_rate,
        "monthly_payment_due": monthly_payment_due,
        "account_status": status,
        "payment_behavior_score": payment_behavior_score,
        "utilization_rate": utilization_rate,
        "months_on_book": months_on_book,
        "ever_30dpd_flag": ever_30,
        "ever_90dpd_flag": ever_90,
    })
    return df


# ─────────────────────────────────────────────────────────────────────────────
# Phase 1B — Monthly snapshot table (vectorized)
# ─────────────────────────────────────────────────────────────────────────────

# Roll rate base probabilities
ROLL_BASE = {
    "current":    {"current": 0.94, "30_dpd": 0.05, "60_dpd": 0.0,  "90_dpd": 0.0,  "charged_off": 0.0,  "paid_off": 0.01},
    "30_dpd":     {"current": 0.25, "30_dpd": 0.35, "60_dpd": 0.40, "90_dpd": 0.0,  "charged_off": 0.0,  "paid_off": 0.0},
    "60_dpd":     {"current": 0.15, "30_dpd": 0.0,  "60_dpd": 0.30, "90_dpd": 0.55, "charged_off": 0.0,  "paid_off": 0.0},
    "90_dpd":     {"current": 0.0,  "30_dpd": 0.0,  "60_dpd": 0.0,  "90_dpd": 0.30, "charged_off": 0.70, "paid_off": 0.0},
    "charged_off":{"current": 0.0,  "30_dpd": 0.0,  "60_dpd": 0.0,  "90_dpd": 0.0,  "charged_off": 1.0,  "paid_off": 0.0},
    "paid_off":   {"current": 0.0,  "30_dpd": 0.0,  "60_dpd": 0.0,  "90_dpd": 0.0,  "charged_off": 0.0,  "paid_off": 1.0},
}
STATUS_ORDER = ["current","30_dpd","60_dpd","90_dpd","charged_off","paid_off"]

def transition_status(statuses, is_subprime, month_ts, rng_local):
    """Vectorized monthly status transition."""
    n = len(statuses)
    new_status = statuses.copy()

    # Rate hike multiplier for subprime
    rate_hike_active = RATE_HIKE_START <= month_ts < RATE_HIKE_END
    subprime_mult = 1.5 if rate_hike_active else 1.0

    # Seasonal boost (Dec=11, Jan=0): higher payment → lower roll-forward
    month_num = month_ts.month
    seasonal_cure_boost = 0.10 if month_num in (12, 1) else 0.0

    for from_status in STATUS_ORDER:
        if from_status in ("charged_off", "paid_off"):
            continue
        mask = statuses == from_status
        if not mask.any():
            continue

        idx = np.where(mask)[0]
        probs = ROLL_BASE[from_status].copy()

        # Apply subprime multiplier to deterioration transitions
        sub_mask = is_subprime[idx]
        probs_arr = np.tile(list(probs.values()), (len(idx), 1)).astype(float)

        if from_status == "current":
            # col 1 = 30_dpd; multiply for subprime, add seasonal cure
            probs_arr[:, 1] *= np.where(sub_mask, subprime_mult, 1.0)
            probs_arr[:, 0] += seasonal_cure_boost  # more stay current
        elif from_status == "30_dpd":
            probs_arr[:, 2] *= np.where(sub_mask, subprime_mult, 1.0)  # 60dpd col
            probs_arr[:, 0] += seasonal_cure_boost                      # cure col
        elif from_status == "60_dpd":
            probs_arr[:, 3] *= np.where(sub_mask, subprime_mult, 1.0)
            probs_arr[:, 0] += seasonal_cure_boost

        # Renormalize rows
        row_sums = probs_arr.sum(axis=1, keepdims=True)
        probs_arr = probs_arr / row_sums

        # Sample transitions
        u = rng_local.uniform(0, 1, len(idx))
        cum = np.cumsum(probs_arr, axis=1)
        chosen = (u[:, None] > cum).sum(axis=1)
        chosen = np.clip(chosen, 0, len(STATUS_ORDER) - 1)
        new_status[idx] = np.array(STATUS_ORDER)[chosen]

    return new_status


def generate_snapshots(accounts_df):
    """Build 7.2M row monthly snapshot table efficiently."""
    print("Building monthly snapshots (this takes ~2–3 minutes)...")

    # Only snapshot active accounts (not paid_off at origination)
    active = accounts_df[accounts_df["account_status"] != "paid_off"].copy()
    account_ids = active["account_id"].values
    orig_dates  = pd.to_datetime(active["origination_date"].values)
    risk_tiers  = active["risk_tier"].values
    product_types = active["product_type"].values
    orig_bal    = active["original_balance"].values.astype(float)
    credit_lim  = active["credit_limit"].values.astype(float)
    monthly_pmt = active["monthly_payment_due"].values
    int_rates   = active["interest_rate"].values
    init_scores = active["current_credit_score"].values.astype(float)
    pbs         = active["payment_behavior_score"].values
    annual_inc  = active["annual_income"].values

    n = len(active)
    is_revolving = np.isin(product_types, ["credit_card","line_of_credit"])
    is_subprime  = risk_tiers == "Subprime"

    # Initialize state
    current_statuses = active["account_status"].values.copy()
    current_balances = active["current_balance"].values.astype(float)
    current_scores   = init_scores.copy()

    rows = []
    snap_rng = np.random.default_rng(SEED + 1)

    for snap_month in SNAPSHOT_MONTHS:
        # Only include accounts that have been originated by this month
        originated = orig_dates <= snap_month
        active_snap = originated & ~np.isin(current_statuses, ["paid_off"])

        idx = np.where(active_snap)[0]
        if len(idx) == 0:
            continue

        stat_snap = current_statuses[idx]
        bal_snap  = current_balances[idx]
        sc_snap   = current_scores[idx]

        # days_past_due
        dpd = np.where(stat_snap == "30_dpd",   30,
              np.where(stat_snap == "60_dpd",   60,
              np.where(stat_snap == "90_dpd",   90,
              np.where(stat_snap == "charged_off", 120, 0))))

        # payment behavior
        is_dec_jan = snap_month.month in (12, 1)
        p_full = np.clip(pbs[idx] / 10 + (0.10 if is_dec_jan else 0.0), 0.1, 0.95)
        p_none = np.clip((1 - pbs[idx] / 10) * 0.3, 0.02, 0.40)
        p_partial = 1 - p_full - p_none

        u_pmt = snap_rng.uniform(0, 1, len(idx))
        payment_made = np.where(
            stat_snap == "charged_off", 0.0,
            np.where(u_pmt < p_none, 0.0,
            np.where(u_pmt < p_none + p_partial,
                     monthly_pmt[idx] * snap_rng.uniform(0.1, 0.9, len(idx)),
                     monthly_pmt[idx]))
        ).round(2)

        payment_ratio = np.where(monthly_pmt[idx] > 0,
                                 np.clip(payment_made / monthly_pmt[idx], 0, 1.5), 0.0).round(4)

        # balance update
        bal_snap = np.where(
            stat_snap == "charged_off", bal_snap,
            np.maximum(0, bal_snap - payment_made + bal_snap * int_rates[idx] / 12)
        ).round(2)

        # utilization
        util = np.where(
            is_revolving[idx] & (credit_lim[idx] > 0),
            np.clip(bal_snap / credit_lim[idx], 0.01, 1.0),
            np.nan
        ).round(4)

        # score drift
        sc_snap += snap_rng.normal(-0.5, 2, len(idx))
        sc_snap = np.clip(sc_snap, 300, 850)

        mob = ((snap_month - orig_dates[idx]) / pd.Timedelta(days=30.44)).astype(int)
        mob = np.clip(mob, 1, 60)

        chunk = {
            "account_id":         account_ids[idx],
            "snapshot_month":     snap_month,
            "account_status":     stat_snap,
            "current_balance":    bal_snap,
            "utilization_rate":   util,
            "credit_score":       sc_snap.astype(int),
            "days_past_due":      dpd,
            "monthly_payment_made": payment_made,
            "monthly_payment_due":  monthly_pmt[idx],
            "payment_ratio":      payment_ratio,
            "risk_tier":          risk_tiers[idx],
            "product_type":       product_types[idx],
            "state":              active["state"].values[idx],
            "months_on_book":     mob,
        }
        rows.append(pd.DataFrame(chunk))

        # Transition statuses for next month
        new_stat = transition_status(
            current_statuses[idx], is_subprime[idx], snap_month, snap_rng
        )
        current_statuses[idx] = new_stat
        current_balances[idx] = bal_snap
        current_scores[idx]   = sc_snap

        if snap_month.month % 6 == 0:
            print(f"  {snap_month.strftime('%Y-%m')}  —  active accounts: {len(idx):,}")

    print("Concatenating snapshots...")
    return pd.concat(rows, ignore_index=True)


# ─────────────────────────────────────────────────────────────────────────────
# Main
# ─────────────────────────────────────────────────────────────────────────────

def main():
    out_dir = Path("data/raw")
    out_dir.mkdir(parents=True, exist_ok=True)

    print("=" * 60)
    print("PHASE 1 — Portfolio Data Generation")
    print("=" * 60)

    print("\n[1/2] Generating account-level table (200,000 accounts)...")
    accounts = generate_accounts()
    accounts.to_csv(out_dir / "portfolio_accounts.csv", index=False)
    print(f"  Saved: {len(accounts):,} accounts")
    print(f"  Status distribution:\n{accounts['account_status'].value_counts().to_string()}")
    print(f"  Risk tier:\n{accounts['risk_tier'].value_counts().to_string()}")

    print("\n[2/2] Generating monthly snapshots...")
    snapshots = generate_snapshots(accounts)
    snapshots.to_csv(out_dir / "portfolio_monthly_snapshots.csv", index=False)
    print(f"  Saved: {len(snapshots):,} rows  ({len(snapshots)/1e6:.1f}M)")
    print(f"  Date range: {snapshots['snapshot_month'].min()} → {snapshots['snapshot_month'].max()}")

    # Verify the 3 signal conditions are present in the data
    print("\n[Signal check]")
    monthly_agg = snapshots.groupby("snapshot_month").apply(
        lambda d: pd.Series({
            "dpd30_rate": (d["days_past_due"] >= 30).mean(),
            "sub_util":   d.loc[d["risk_tier"]=="Subprime","utilization_rate"].mean(),
            "pay_ratio":  d["payment_ratio"].mean(),
        })
    ).reset_index()
    q1_2023 = monthly_agg[monthly_agg["snapshot_month"].between("2023-01-01","2023-03-31")]
    q4_2022 = monthly_agg[monthly_agg["snapshot_month"].between("2022-10-01","2022-12-31")]
    print(f"  2023-Q1 avg 30dpd rate: {q1_2023['dpd30_rate'].mean():.4f}")
    print(f"  2022-Q4 avg subprime util: {q4_2022['sub_util'].mean():.4f}")

    print(f"\nDone. Files saved to {out_dir.resolve()}")
    print("=" * 60)


if __name__ == "__main__":
    main()
