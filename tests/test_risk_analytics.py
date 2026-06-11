import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent))
import pytest
import numpy as np
import pandas as pd

# Shared fixture
@pytest.fixture(scope="module")
def sample_snapshots():
    np.random.seed(42)
    months = pd.date_range("2021-01-01", "2023-12-01", freq="MS")
    rows = []
    for m in months:
        n = 1000
        rows.append(pd.DataFrame({
            "snapshot_month": m,
            "account_id": [f"ACC-{i:08d}" for i in range(n)],
            "account_status": np.random.choice(["current","30_dpd","60_dpd","90_dpd","charged_off","paid_off"],
                                                n, p=[0.80,0.07,0.04,0.03,0.04,0.02]),
            "current_balance": np.random.lognormal(9, 0.7, n),
            "utilization_rate": np.where(np.random.random(n) > 0.5, np.random.beta(3,4,n), np.nan),
            "credit_score": np.clip(np.random.normal(650, 70, n), 300, 850).astype(int),
            "days_past_due": np.random.choice([0,30,60,90,120], n, p=[0.80,0.07,0.04,0.03,0.06]),
            "monthly_payment_made": np.random.uniform(50, 800, n),
            "monthly_payment_due":  np.random.uniform(80, 800, n),
            "payment_ratio": np.clip(np.random.normal(0.85, 0.2, n), 0, 1.5),
            "risk_tier": np.random.choice(["Prime","Near-Prime","Subprime"], n, p=[0.35,0.35,0.30]),
            "product_type": np.random.choice(["personal_loan","credit_card","line_of_credit"], n, p=[0.5,0.35,0.15]),
            "state": np.random.choice(["CA","TX","FL","NY","IL"], n),
            "months_on_book": np.random.randint(1, 36, n),
        }))
    return pd.concat(rows, ignore_index=True)

def test_delinquency_rates_sum(sample_snapshots):
    from src.risk_analytics import compute_delinquency_rates
    month = sample_snapshots["snapshot_month"].iloc[0]
    result = compute_delinquency_rates(sample_snapshots, month)
    assert not result.empty
    for col in ["dpd30_rate","dpd60_rate","dpd90_rate","co_rate"]:
        assert result[col].iloc[0] <= 1.0

def test_roll_rates_sum_to_one(sample_snapshots):
    from src.risk_analytics import compute_roll_rates
    months = sorted(sample_snapshots["snapshot_month"].unique())
    _, prob = compute_roll_rates(sample_snapshots, months[0], months[1])
    if not prob.empty:
        for idx in prob.index:
            row_sum = prob.loc[idx].sum()
            assert abs(row_sum - 1.0) < 0.02, f"Row '{idx}' sums to {row_sum:.4f}"

def test_vintage_analysis_shape(sample_snapshots):
    from src.risk_analytics import compute_vintage_analysis
    result = compute_vintage_analysis(sample_snapshots, "charge_off_rate", range(1, 13))
    assert not result.empty
    assert result.shape[1] <= 12

def test_detect_performance_shifts_alert_levels(sample_snapshots):
    from src.risk_analytics import detect_performance_shifts
    result = detect_performance_shifts(sample_snapshots, lookback_months=3, threshold_stddev=2.0)
    if not result.empty:
        assert result["alert_level"].isin(["INFO","WARNING","CRITICAL","OK"]).all()
        critical = result[result["alert_level"]=="CRITICAL"]
        warning  = result[result["alert_level"]=="WARNING"]
        if not critical.empty and not warning.empty:
            assert critical["z_score"].abs().min() >= warning["z_score"].abs().min() - 0.01

def test_hhi_range(sample_snapshots):
    from src.risk_analytics import compute_concentration_risk
    months = sorted(sample_snapshots["snapshot_month"].unique())
    result = compute_concentration_risk(sample_snapshots, months[-1], "risk_tier")
    assert 0 <= result["hhi"] <= 1.0
