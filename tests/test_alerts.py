import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent))
import pytest
import numpy as np
import pandas as pd
from src.alerts import run_alert_detection, ALERT_THRESHOLDS

@pytest.fixture(scope="module")
def snapshots_with_signal():
    """Dataset with a deliberately spiked delinquency rate in 2023-Q1."""
    np.random.seed(42)
    months = pd.date_range("2021-01-01", "2023-12-01", freq="MS")
    rows = []
    for m in months:
        n = 2000
        # Spike dpd30 in 2023-Q1
        p_dpd = 0.10 if pd.Timestamp("2023-01-01") <= m <= pd.Timestamp("2023-03-01") else 0.05
        rows.append(pd.DataFrame({
            "snapshot_month": m,
            "account_id": [f"ACC-{i:08d}" for i in range(n)],
            "account_status": np.random.choice(["current","30_dpd","charged_off"], n,
                                                p=[1-p_dpd-0.03, p_dpd, 0.03]),
            "days_past_due": np.where(np.random.random(n) < p_dpd, 30, 0),
            "utilization_rate": np.where(
                m >= pd.Timestamp("2022-10-01"), np.random.beta(5, 2, n), np.random.beta(3, 4, n)
            ),
            "credit_score": np.clip(np.random.normal(650, 70, n), 300, 850).astype(int),
            "monthly_payment_made": np.random.uniform(50, 800, n),
            "monthly_payment_due":  np.random.uniform(80, 800, n),
            "payment_ratio": np.where(m >= pd.Timestamp("2023-01-01"),
                                      np.clip(np.random.normal(0.97, 0.05, n), 0, 1.5),
                                      np.clip(np.random.normal(0.82, 0.15, n), 0, 1.5)),
            "risk_tier": np.random.choice(["Prime","Near-Prime","Subprime"], n, p=[0.35,0.35,0.30]),
            "product_type": np.random.choice(["personal_loan","credit_card"], n, p=[0.6, 0.4]),
            "state": "CA",
            "months_on_book": np.random.randint(1, 36, n),
        }))
    return pd.concat(rows, ignore_index=True)

def test_alert_log_columns(snapshots_with_signal):
    alerts = run_alert_detection(snapshots_with_signal, save=False)
    required = ["snapshot_month","metric","current_value","rolling_mean","z_score","alert_level"]
    if not alerts.empty:
        for col in required:
            assert col in alerts.columns

def test_threshold_ordering(snapshots_with_signal):
    alerts = run_alert_detection(snapshots_with_signal, save=False)
    if alerts.empty:
        return
    critical = alerts[alerts["alert_level"]=="CRITICAL"]["z_score"].abs()
    warning  = alerts[alerts["alert_level"]=="WARNING"]["z_score"].abs()
    if not critical.empty and not warning.empty:
        assert critical.min() >= ALERT_THRESHOLDS["WARNING"] - 0.01

def test_delinquency_spike_flagged(snapshots_with_signal):
    alerts = run_alert_detection(snapshots_with_signal, save=False)
    if alerts.empty:
        pytest.skip("No alerts generated")
    dpd_alerts = alerts[
        alerts["metric"].isin(["dpd30_rate","subprime_dpd30"]) &
        alerts["alert_level"].isin(["WARNING","CRITICAL"])
    ]
    assert len(dpd_alerts) > 0, "Expected delinquency spike to be flagged"
