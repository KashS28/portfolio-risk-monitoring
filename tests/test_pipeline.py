import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent))
import pytest
import subprocess

DATA_PATH = Path(__file__).parent.parent / "data/raw/portfolio_monthly_snapshots.csv"
ACCOUNTS_PATH = Path(__file__).parent.parent / "data/raw/portfolio_accounts.csv"

def test_pipeline_runs(tmp_path):
    """Monthly pipeline runs end-to-end without error."""
    if not DATA_PATH.exists():
        pytest.skip("Data not generated. Run: make data")
    result = subprocess.run(
        [sys.executable, "scripts/monthly_report_pipeline.py", "--month", "2023-06"],
        capture_output=True, text=True,
        cwd=str(Path(__file__).parent.parent),
    )
    assert result.returncode == 0, f"Pipeline failed:\n{result.stderr[-2000:]}"

def test_report_pdf_nonempty():
    """Generated PDF is > 50KB."""
    pdf_path = Path(__file__).parent.parent / "outputs/monthly_reports/monthly_report_2023_06.pdf"
    if not pdf_path.exists():
        pytest.skip("PDF not generated yet.")
    assert pdf_path.stat().st_size > 50_000, f"PDF too small: {pdf_path.stat().st_size} bytes"

def test_alert_log_created():
    """alert_log.csv is created by the pipeline."""
    alert_path = Path(__file__).parent.parent / "outputs/alert_log.csv"
    if not alert_path.exists():
        pytest.skip("alert_log.csv not created yet.")
    import pandas as pd
    df = pd.read_csv(alert_path)
    assert len(df) > 0
    assert "alert_level" in df.columns

def test_stress_results_created():
    """stress_test_results.csv is created by the pipeline."""
    p = Path(__file__).parent.parent / "outputs/stress_test_results.csv"
    if not p.exists():
        pytest.skip("stress_test_results.csv not created yet.")
    import pandas as pd
    df = pd.read_csv(p)
    assert len(df) == 5  # 5 scenarios
    assert "scenario" in df.columns
