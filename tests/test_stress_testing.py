import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent))
import pytest
import numpy as np
import pandas as pd
from src.stress_testing import run_stress_test, run_all_scenarios, SCENARIOS

@pytest.fixture(scope="module")
def mini_portfolio():
    np.random.seed(42)
    months = pd.date_range("2021-01-01", "2023-12-01", freq="MS")
    rows = []
    for m in months:
        n = 500
        rows.append(pd.DataFrame({
            "snapshot_month": m,
            "account_id": [f"ACC-{i:08d}" for i in range(n)],
            "account_status": np.random.choice(["current","30_dpd","60_dpd","90_dpd","charged_off"],
                                                n, p=[0.82,0.07,0.04,0.03,0.04]),
            "current_balance": np.random.lognormal(9, 0.7, n),
            "utilization_rate": np.random.beta(3,4,n),
            "days_past_due": np.random.choice([0,30,60,90,120], n, p=[0.82,0.07,0.04,0.03,0.04]),
            "monthly_payment_made": np.random.uniform(50, 800, n),
            "monthly_payment_due":  np.random.uniform(80, 800, n),
            "payment_ratio": np.clip(np.random.normal(0.85, 0.2, n), 0, 1.5),
            "risk_tier": np.random.choice(["Prime","Near-Prime","Subprime"], n, p=[0.35,0.35,0.30]),
            "product_type": np.random.choice(["personal_loan","credit_card","line_of_credit"], n, p=[0.5,0.35,0.15]),
            "interest_rate": np.random.uniform(0.08, 0.30, n),
        }))
    return pd.concat(rows, ignore_index=True)

@pytest.fixture(scope="module")
def mini_macro():
    from src.macro_data import generate_macro_indicators
    return generate_macro_indicators(save=False)

def test_baseline_scenario(mini_portfolio, mini_macro):
    result = run_stress_test(mini_portfolio, mini_macro, "baseline")
    assert result["scenario_name"] == "baseline"
    b = result["baseline_metrics"]
    p12 = result["projected_12m"]
    for key in ["dpd30_rate","co_rate"]:
        assert abs(p12[key] - b.get(key, p12[key])) < 0.001, \
            f"Baseline projection should match observed for {key}"

def test_severe_worse_than_baseline(mini_portfolio, mini_macro):
    baseline = run_stress_test(mini_portfolio, mini_macro, "baseline")
    severe   = run_stress_test(mini_portfolio, mini_macro, "severe_recession")
    assert severe["projected_12m"]["co_rate"] > baseline["projected_12m"]["co_rate"]
    assert severe["projected_12m"]["dpd30_rate"] > baseline["projected_12m"]["dpd30_rate"]

def test_all_scenarios_required_columns(mini_portfolio, mini_macro):
    summary = run_all_scenarios(mini_portfolio, mini_macro, save=False)
    required = ["scenario","dpd30_rate_12m","co_rate_12m","ncl_12m_mm","revenue_impact_pct"]
    for col in required:
        assert col in summary.columns, f"Missing column: {col}"

def test_ncl_positive(mini_portfolio, mini_macro):
    for name in SCENARIOS:
        result = run_stress_test(mini_portfolio, mini_macro, name)
        assert result["ncl_12m_dollars"] >= 0, f"NCL should be non-negative for {name}"
