# Portfolio Risk Monitoring System

A production-style portfolio risk monitoring platform that processes 200K synthetic consumer credit accounts across 36 months, detecting delinquency signals, running macroeconomic stress tests, and surfacing insights through an interactive Streamlit dashboard and automated PDF reporting.

## Key Metrics (from outputs)

| Metric | Value |
|---|---|
| Accounts monitored | 200,000 |
| Monthly snapshot rows | 7,200,000 |
| Historical window | 36 months |
| Stress scenarios | 5 |
| Risk signals detected | 3 |

## Quickstart

```bash
make install
make all
make dashboard
```

> **macOS note:** If you see a `venv` activation error, run `python3 -m venv .venv && source .venv/bin/activate` manually before running `make install`.

## Project Structure

```
portfolio-risk-monitoring/
├── Makefile
├── README.md
├── requirements.txt
├── data/
│   └── raw/
│       ├── portfolio_accounts.csv       # 200K account-level attributes
│       ├── monthly_snapshots.csv        # 7.2M monthly balance/payment rows
│       └── macro_indicators.csv         # UNRATE, CPI, FEDFUNDS (36 months)
├── src/
│   ├── __init__.py
│   ├── risk_analytics.py               # Delinquency, roll rates, vintage curves
│   ├── macro_features.py               # Stress index, Granger lags, regime flags
│   ├── alerts.py                       # Rolling Z-score alert engine
│   └── stress_testing.py               # 5-scenario stress test engine
├── scripts/
│   ├── generate_portfolio_data.py      # Synthetic data generation
│   └── monthly_report_pipeline.py      # ReportLab PDF report (10 pages)
├── dashboard/
│   └── app.py                          # Streamlit + Plotly interactive dashboard
├── outputs/
│   ├── alert_log.csv
│   ├── stress_test_results.csv
│   └── reports/
│       └── monthly_report_2023-06.pdf
├── notebooks/
│   └── exploratory_analysis.ipynb
├── tests/
│   ├── test_risk_analytics.py
│   ├── test_alerts.py
│   └── test_stress_testing.py
└── docs/
    └── case_study.md
```

## What This System Does

- **Delinquency and roll rate monitoring:** Computes 30/60/90-day delinquency rates and bucket-to-bucket roll rate matrices monthly, segmented by risk tier and vintage cohort, to surface early deterioration before it reaches charge-off.
- **Macro-credit linkage:** Uses Granger causality testing to establish lag relationships between UNRATE, CPI, and FEDFUNDS and portfolio delinquency rates, then constructs a Composite Stress Index as a real-time macro risk overlay for alert triage.
- **Automated alerting:** Fires INFO, WARNING, and CRITICAL alerts using a rolling 6-month Z-score monitor on all key portfolio metrics, with thresholds dynamically tightened when the Composite Stress Index crosses 1.5.
- **Stress testing:** Projects portfolio net credit losses and revenue impact across five macroeconomic scenarios (Baseline through Severe Recession) using OLS-estimated sensitivity coefficients with subprime amplification factors.
- **Interactive dashboard and PDF reporting:** Delivers findings through a 5-tab Streamlit dashboard with real-time filtering and a 10-page ReportLab PDF monthly report formatted for senior credit committee review.

## Stress Test Results Preview

| Scenario | 30-DPD 12M | CO Rate 12M | NCL ($M) | Rev Impact |
|---|---|---|---|---|
| Baseline | 5.2% | 3.8% | $18M | — |
| Mild Recession | 6.4% | 5.1% | $24M | -4.2% |
| Severe Recession | 8.7% | 6.2% | $47M | -8.1% |
| Stagflation | 8.1% | 5.8% | $38M | -11.3% |
| Rate Shock | 6.0% | 4.9% | $23M | -6.5% |

## Technologies

| Technology | Purpose |
|---|---|
| Python 3.11+ | Core language |
| pandas / numpy | Data wrangling and analytics |
| statsmodels | Granger causality, OLS regression, time-series modeling |
| scikit-learn | Feature scaling, clustering for risk tier segmentation |
| Streamlit | Interactive dashboard |
| Plotly | Charts and visualizations |
| ReportLab | PDF report generation |

## Author

**Kashish Shah** | shah.kashishh@northeastern.edu
