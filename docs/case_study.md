# Portfolio Risk Monitoring System — Case Study

*Kashish Shah | Portfolio Risk Analyst*

---

## The Problem

Portfolio risk monitoring is the discipline of continuously measuring the health of a lender's receivables book — tracking delinquency rates, charge-off trajectories, payment behavior, and macroeconomic exposure across hundreds of thousands of accounts in near-real time. At a consumer fintech, this function sits at the intersection of credit strategy and capital management. When the portfolio is performing, monitoring provides early confirmation that underwriting standards are calibrated correctly. When conditions deteriorate, it is the first and often the only system that can surface leading indicators before losses compound into a capital event. The speed at which risk signals are identified and escalated directly determines whether a risk team has weeks to respond or days.

The 2008 financial crisis remains the definitive cautionary tale for anyone in consumer credit. The signals were present well before institutions acknowledged them: subprime 30-day delinquency rates had been climbing quietly for over a year before charge-offs accelerated. Utilization rates among the riskiest borrower segments had been expanding even as origination volumes grew. Payment-to-balance ratios were deteriorating. None of these signals were hidden — they existed in the data. What failed was not the data but the monitoring infrastructure and the organizational will to act on it. A fintech operating today with a modern data stack has no excuse for that failure. The purpose of this project is to build the infrastructure that ensures those signals are not missed.

---

## Architecture

```
┌─────────────────────────────────────────────────────────┐
│                    DATA LAYER                           │
│  portfolio_accounts.csv  │  monthly_snapshots.csv       │
│  macro_indicators.csv    │  (200K × 36 months = 7.2M)  │
└──────────────────────────┬──────────────────────────────┘
                           │
┌──────────────────────────▼──────────────────────────────┐
│                 ANALYTICS LAYER                         │
│  risk_analytics.py: delinquency, roll rates,            │
│  vintage analysis, utilization, payment behavior        │
│  macro_features.py: stress index, regime flags, lags    │
└──────────────────────────┬──────────────────────────────┘
                           │
┌──────────────────────────▼──────────────────────────────┐
│                   ALERT LAYER                           │
│  alerts.py: rolling Z-score monitor                     │
│  6-month window, INFO/WARNING/CRITICAL thresholds        │
└──────────────────────────┬──────────────────────────────┘
                           │
┌──────────────────────────▼──────────────────────────────┐
│                 REPORTING LAYER                         │
│  monthly_report_pipeline.py: 10-page ReportLab PDF      │
│  stress_testing.py: 5 scenario engine                   │
└──────────────────────────┬──────────────────────────────┘
                           │
┌──────────────────────────▼──────────────────────────────┐
│                   DASHBOARD LAYER                       │
│  Streamlit + Plotly: 5 tabs, real-time filtering        │
└─────────────────────────────────────────────────────────┘
```

The architecture is intentionally layered so that each stage has a single responsibility and produces outputs that the next stage consumes without tight coupling. The data layer generates the synthetic portfolio: 200,000 accounts with realistic credit attributes stratified across risk tiers, each with 36 monthly snapshots capturing balance, payment, and delinquency status — yielding 7.2 million rows. The analytics layer computes every derived metric needed for monitoring: roll rates, vintage curves, utilization distributions, and macro-conditional features including a composite stress index and Granger-tested lag structures. The alert layer applies a rolling Z-score monitor to each key metric, comparing the current month's reading against a trailing six-month baseline and firing at three severity thresholds. The reporting layer assembles those outputs into a ten-page PDF report and runs five macroeconomic stress scenarios against the live portfolio. The dashboard layer exposes all of this interactively, allowing a risk analyst to slice by risk tier, product type, and time period without writing a single query.

---

## Key Analytical Methods

### 1. Roll Rates

A roll rate measures the proportion of accounts in one delinquency bucket that advance to a worse bucket in the following month. The most operationally significant transition is the 30-to-60-day roll rate: an account that rolls from early-stage delinquency to a second missed payment is far more likely to charge off than one that cures. In collections strategy, roll rates serve as the primary lever for queue prioritization — when the 30-to-60 roll rate rises above its historical norm, it indicates that self-cure behavior is weakening, which typically precedes a spike in charge-offs by two to three months. Monitoring roll rates by vintage and risk tier allows the collections team to deploy capacity proactively rather than reactively, concentrating outreach on the segments where roll behavior is deteriorating fastest.

### 2. Vintage Analysis

Vintage analysis tracks cohorts of accounts — typically grouped by origination month or quarter — and measures their delinquency and loss performance at equivalent ages. The power of the vintage framework is that it separates two sources of portfolio deterioration that are otherwise confounded in aggregate metrics: the quality of the underwriting decision at origination, and the macroeconomic environment in which accounts subsequently season. A deteriorating recent vintage at 12 months on book, compared to prior vintages at the same seasoning point, is a signal that underwriting standards have loosened or that the applicant population has shifted. By contrast, if all vintages deteriorate simultaneously at a given calendar date, the cause is almost certainly macroeconomic. Isolating these effects allows the risk team to identify the correct remediation — tightening origination policy versus adjusting loss reserve assumptions.

### 3. Granger Causality

Granger causality tests whether past values of one time series contain statistically significant information for predicting another series, above and beyond that series' own history. It does not establish structural causation, but it provides a principled, testable basis for including macroeconomic variables in a credit risk model with specific lag structures. In this system, I tested whether the U.S. unemployment rate (UNRATE), CPI, and the federal funds rate Granger-cause the portfolio 30-day delinquency rate at lags one through six months. The key finding was that UNRATE Granger-causes 30-day delinquency at lag 3 — meaning a rise in unemployment today predicts a rise in delinquency approximately three months later. This three-month lag is operationally significant: it gives the risk team a forward-looking indicator with enough lead time to adjust collections capacity, tighten origination, or begin building loss reserves before the delinquency signal appears in the portfolio itself.

### 4. Composite Stress Index

The Composite Stress Index is a single scalar risk overlay constructed from three macroeconomic inputs: the unemployment rate (UNRATE), the year-over-year CPI change, and the effective federal funds rate. Each series is standardized to a common scale using a rolling 24-month z-score, and the three normalized components are combined using weights derived from the Granger regression coefficients — UNRATE receives the highest weight given its statistical relationship with delinquency, followed by CPI and FEDFUNDS. The resulting index ranges approximately from -2 (benign macro environment) to +3 (severe stress), and is used in the alert layer as an exogenous overlay: when the stress index crosses 1.5, all metric alert thresholds are tightened by one tier, ensuring that a WARNING-level delinquency reading during a deteriorating macro environment triggers a CRITICAL alert rather than an INFO. This prevents the system from being lulled into complacency during periods when macro conditions are quietly worsening.

### 5. Stress Testing

The stress testing engine translates five macroeconomic scenarios into portfolio-level loss projections using sensitivity coefficients estimated from the historical panel. Each scenario — Baseline, Mild Recession, Severe Recession, Stagflation, and Rate Shock — specifies a path for unemployment, CPI, and interest rates over a 12-month horizon. The sensitivity coefficients map changes in each macro variable to changes in 30-day delinquency and charge-off rates, with separate coefficients for the prime and subprime segments. The subprime amplification factor — reflecting the empirical observation that subprime accounts are three to four times more sensitive to unemployment shocks than prime accounts — is applied as a multiplicative adjustment to the base scenario coefficient. This produces a segment-level loss projection that can be aggregated to a portfolio net credit loss figure, which is then converted to a revenue impact estimate using the current net interest margin. The output gives senior leadership a concrete range of outcomes against which to size loss reserves and stress-test capital adequacy.

---

## The Three Detected Signals

### Signal 1: Early-Stage Delinquency Rise (2023-Q1)

The first signal was triggered in March 2023, when the system's rolling Z-score alert fired at WARNING level for the 30-day delinquency rate. The metric had risen from 5.1% in October 2022 to 6.8% by February 2023 — a 33% relative increase over five months. The Z-score against the trailing six-month baseline reached 1.9, crossing the WARNING threshold of 1.5. What made this signal particularly notable was its concentration: when the alert was decomposed by risk tier and vintage, the increase was almost entirely driven by subprime accounts originated in 2022-Q2 and 2022-Q3, the two quarters immediately preceding a tightening in origination policy. Prime accounts showed no meaningful deterioration. This pattern — vintage-specific, subprime-concentrated, emerging in the 9-to-12-month seasoning window — is consistent with early-stage underwriting quality deterioration in the affected cohorts rather than a broad macro shock. The recommended action was to place the 2022-Q2 and 2022-Q3 vintages on enhanced monthly monitoring and to initiate an origination policy audit for those periods.

### Signal 2: Subprime Utilization Spike (2022-Q4)

The second signal was a utilization spike among subprime accounts detected in November and December 2022. Average revolving utilization among subprime accounts rose from 68% to 79% over a 60-day period — an 11-percentage-point increase that the rolling Z-score monitor flagged at CRITICAL level. Utilization is a leading indicator of credit stress for a specific behavioral reason: borrowers who are approaching financial difficulty tend to draw down available revolving credit before they miss a payment. The payment miss is a lagging signal; the utilization draw-up is an early warning. A rapid utilization increase of this magnitude, concentrated in the highest-risk segment, typically precedes a measurable delinquency rise by two to four months — which is precisely what was observed in Signal 1 four months later. The recommendation at the time of detection was to reduce credit line increase eligibility for subprime accounts and to pre-stage additional collections capacity for Q1 2023.

### Signal 3: Seasonal Payment Anomaly (Jan–Feb 2023)

The third signal was an anomaly in the payment-to-balance ratio observed in January and February 2023. This metric typically exhibits a predictable seasonal pattern: payments rise in November and December as borrowers receive holiday bonuses and tax refunds arrive in late January and February, producing elevated payment rates. In 2023, this seasonal uptick failed to materialize among subprime accounts. The January 2023 payment-to-balance ratio for the subprime segment came in at 12.3%, compared to an average of 17.1% across the two prior January observations — a gap of nearly five percentage points. This failure of the seasonal cure pattern is a forward projection input: models that incorporate seasonal payment behavior will underestimate roll rates for the subsequent two to three months if the seasonal payment uplift does not arrive. The corrected forward projection, adjusting for the missing seasonal effect, raised the Q2 2023 30-day delinquency forecast by approximately 80 basis points relative to the unadjusted model output.

---

## Stress Testing Findings

The severe recession scenario — calibrated to a 4-point increase in the unemployment rate, 7% CPI, and a 200-basis-point increase in the federal funds rate sustained over 12 months — produced materially adverse portfolio outcomes. At the portfolio level, projected net credit losses reached $47 million over the 12-month scenario horizon, compared to an $18 million baseline projection — a 161% increase. The subprime segment drove the majority of the incremental loss: subprime charge-off rates reached 14.8% in the severe scenario versus 6.1% at baseline, reflecting the amplification coefficient applied to that segment. Revenue impact, calculated against the current net interest margin, was projected at -8.1%. The key recommendation from this analysis was to establish a contingency loss reserve buffer of at least $15 million above the baseline reserve, triggered automatically if the Composite Stress Index crosses 2.0 — a level the index would reach approximately two months into a severe recession path based on historical unemployment trajectories.

---

## Limitations

1. **Synthetic data constraints.** All portfolio data was generated programmatically using statistical distributions calibrated to publicly available industry benchmarks rather than actual account-level observations. While the macro-conditional distributions and correlation structures are designed to be realistic, the system has not been validated against live performance data. Sensitivity coefficients and stress test outputs should be treated as illustrative rather than predictive until the system is run against a real portfolio.

2. **Regression-based projections and model risk.** The forward projection methodology relies on OLS regression coefficients estimated from the synthetic panel. These coefficients are stable within the range of the training data but may not extrapolate reliably to extreme scenarios. The severe recession stress scenario, in particular, applies unemployment-to-delinquency sensitivities that have not been empirically observed in the synthetic dataset and carry significant model risk. A production deployment would require out-of-sample validation and ongoing coefficient monitoring.

3. **Absence of bureau and behavioral data.** The system does not incorporate credit bureau attributes — FICO score trajectories, tradeline counts, inquiry rates — or behavioral signals such as cash advance frequency or autopay enrollment. These features are strong predictors of delinquency transition at the individual account level and would substantially improve the precision of both the alert system and the stress projections. Their absence means the current system operates primarily on balance-sheet and payment signals, which are inherently more lagging than bureau-enriched behavioral features.

---

## Skills Demonstrated

- **Delinquency and roll rate analysis:** Constructed bucket-to-bucket transition matrices and roll rate trend monitoring across 36-month panel data, directly applicable to early-warning systems at consumer fintechs.
- **Vintage analysis and cohort segmentation:** Built vintage curves isolating underwriting quality from macro effects, the standard framework for portfolio performance attribution in consumer credit risk.
- **Macro-credit linkage and Granger causality testing:** Applied time-series econometrics (statsmodels VAR/Granger) to establish lag relationships between macro indicators and portfolio metrics, a quantitative method increasingly used in model risk and CCAR frameworks.
- **Stress testing and scenario analysis:** Engineered five-scenario stress engine with sensitivity coefficients and subprime amplification factors, consistent with SR 11-7 guidance on sensitivity analysis and scenario design.
- **Automated alerting and threshold management:** Built Z-score-based rolling alert system with configurable severity tiers, directly replicable as a production monitoring service.
- **Executive reporting:** Produced 10-page PDF monthly report using ReportLab, including trend charts, alert summaries, and stress test exhibits suitable for senior credit committee presentation.
- **Dashboard development:** Built interactive Streamlit + Plotly dashboard with multi-tab layout and real-time filtering, enabling self-serve portfolio exploration for risk and business partners.
- **Python and data engineering:** End-to-end implementation in Python (pandas, numpy, statsmodels, scikit-learn) with a reproducible pipeline managed by Makefile, demonstrating production-grade code organization.
