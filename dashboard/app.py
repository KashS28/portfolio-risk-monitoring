"""
Phase 8 — Portfolio Risk Monitoring Dashboard
Run: streamlit run dashboard/app.py
"""

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent))

import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import warnings
warnings.filterwarnings('ignore')

st.set_page_config(
    page_title="Portfolio Risk Monitor",
    page_icon="📈",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown("""
<style>
    .stApp { background-color: #0f1117; }
    .metric-card {
        background: #1e2130; border-radius: 8px; padding: 16px;
        text-align: center; border: 1px solid #2d3748; margin: 4px;
    }
    .metric-value { font-size: 1.8rem; font-weight: bold; color: #63b3ed; }
    .metric-label { font-size: 0.8rem; color: #a0aec0; }
    .metric-delta-up   { font-size: 0.75rem; color: #fc8181; }
    .metric-delta-down { font-size: 0.75rem; color: #68d391; }
    h1, h2, h3 { color: #e2e8f0 !important; }
    .alert-critical { background: #742a2a; border-radius: 4px; padding: 8px; margin: 4px 0; }
    .alert-warning  { background: #7b341e; border-radius: 4px; padding: 8px; margin: 4px 0; }
    .alert-info     { background: #1a365d; border-radius: 4px; padding: 8px; margin: 4px 0; }
</style>
""", unsafe_allow_html=True)

THEME = "plotly_dark"
BASE_DIR = Path(__file__).parent.parent

# ── Data loading ──────────────────────────────────────────────────────────

@st.cache_data
def load_snapshots():
    p = BASE_DIR / "data/raw/portfolio_monthly_snapshots.csv"
    if not p.exists():
        return _generate_demo_snapshots()
    df = pd.read_csv(p)
    df["snapshot_month"] = pd.to_datetime(df["snapshot_month"])
    return df

@st.cache_data
def load_accounts():
    p = BASE_DIR / "data/raw/portfolio_accounts.csv"
    if not p.exists():
        return pd.DataFrame()
    return pd.read_csv(p, parse_dates=["origination_date"])

@st.cache_data
def load_macro():
    p = BASE_DIR / "data/raw/macro_indicators.csv"
    if not p.exists():
        return pd.DataFrame()
    df = pd.read_csv(p)
    df["date"] = pd.to_datetime(df["date"])
    return df

@st.cache_data
def load_alerts():
    p = BASE_DIR / "outputs/alert_log.csv"
    if not p.exists():
        return pd.DataFrame()
    df = pd.read_csv(p)
    df["snapshot_month"] = pd.to_datetime(df["snapshot_month"])
    return df

@st.cache_data
def load_stress():
    p = BASE_DIR / "outputs/stress_test_results.csv"
    if not p.exists():
        return pd.DataFrame()
    return pd.read_csv(p)

def _generate_demo_snapshots():
    """Minimal demo data if real data not yet generated."""
    np.random.seed(42)
    months = pd.date_range("2021-01-01", "2023-12-01", freq="MS")
    rows = []
    for m in months:
        n = 5000
        dpd_rates = np.random.beta(1.5, 20, n)
        rows.append(pd.DataFrame({
            "snapshot_month": m, "account_id": [f"ACC-{i:08d}" for i in range(n)],
            "account_status": np.random.choice(["current","30_dpd","60_dpd","90_dpd","charged_off"],
                                                n, p=[0.82,0.07,0.04,0.03,0.04]),
            "current_balance": np.random.lognormal(9, 0.7, n),
            "utilization_rate": np.random.beta(3, 4, n),
            "credit_score": np.clip(np.random.normal(650, 70, n), 300, 850).astype(int),
            "days_past_due": np.random.choice([0, 30, 60, 90, 120], n, p=[0.82, 0.07, 0.04, 0.03, 0.04]),
            "monthly_payment_made": np.random.uniform(100, 1000, n),
            "monthly_payment_due": np.random.uniform(120, 1000, n),
            "payment_ratio": np.clip(np.random.normal(0.85, 0.2, n), 0, 1.5),
            "risk_tier": np.random.choice(["Prime","Near-Prime","Subprime"], n, p=[0.35, 0.35, 0.30]),
            "product_type": np.random.choice(["personal_loan","credit_card","line_of_credit"], n, p=[0.5, 0.35, 0.15]),
            "state": np.random.choice(["CA","TX","FL","NY","IL","OH","GA","NC","MI","WA"], n),
            "months_on_book": np.random.randint(1, 36, n),
        }))
    return pd.concat(rows, ignore_index=True)

snapshots = load_snapshots()
accounts  = load_accounts()
macro_raw = load_macro()
alerts    = load_alerts()
stress    = load_stress()

# ── Sidebar ────────────────────────────────────────────────────────────────
st.sidebar.title("⚙️ Filters")
st.sidebar.markdown("---")

all_months = sorted(snapshots["snapshot_month"].dt.to_period("M").unique())
min_m, max_m = str(all_months[0]), str(all_months[-1])

if len(all_months) >= 2:
    sel_range = st.sidebar.select_slider(
        "Date Range", options=[str(m) for m in all_months],
        value=(str(all_months[max(0,len(all_months)-12)]), str(all_months[-1]))
    )
    date_mask = (
        (snapshots["snapshot_month"].dt.to_period("M").astype(str) >= sel_range[0]) &
        (snapshots["snapshot_month"].dt.to_period("M").astype(str) <= sel_range[1])
    )
else:
    date_mask = pd.Series([True] * len(snapshots))

risk_tiers = ["All"] + sorted(snapshots["risk_tier"].unique().tolist())
sel_tier = st.sidebar.selectbox("Risk Tier", risk_tiers)

products = ["All"] + sorted(snapshots["product_type"].unique().tolist())
sel_product = st.sidebar.selectbox("Product Type", products)

tier_mask = (snapshots["risk_tier"] == sel_tier) if sel_tier != "All" else pd.Series([True]*len(snapshots))
prod_mask = (snapshots["product_type"] == sel_product) if sel_product != "All" else pd.Series([True]*len(snapshots))

dff = snapshots[date_mask & tier_mask & prod_mask].copy()
st.sidebar.markdown(f"**Records:** {len(dff):,}")

# ── Monthly aggregation (for current and prior month) ────────────────────
def monthly_metrics(df):
    return df.groupby("snapshot_month").apply(lambda g: pd.Series({
        "n_accounts":    len(g),
        "total_balance": g["current_balance"].sum(),
        "dpd30_rate":    (g["days_past_due"] >= 30).mean(),
        "dpd60_rate":    (g["days_past_due"] >= 60).mean(),
        "dpd90_rate":    (g["days_past_due"] >= 90).mean(),
        "co_rate":       (g["account_status"] == "charged_off").mean(),
        "avg_util":      g["utilization_rate"].mean(),
        "payment_rate":  g["payment_ratio"].mean(),
    })).reset_index()

monthly = monthly_metrics(snapshots[date_mask & tier_mask & prod_mask])
monthly["snapshot_month"] = pd.to_datetime(monthly["snapshot_month"])

latest_m  = monthly.iloc[-1] if len(monthly) else pd.Series()
prior_m   = monthly.iloc[-2] if len(monthly) > 1 else latest_m

def delta_badge(curr, prev, reverse=False):
    d = curr - prev
    if d == 0:
        return "→ 0.00%"
    sign = "▲" if d > 0 else "▼"
    color = "red" if (d > 0 and not reverse) or (d < 0 and reverse) else "green"
    return f":{color}[{sign} {abs(d):.2%}]"

# ═══════════════════════════════════════════════════════════════════════════
# TAB 1 — Portfolio Summary
# ═══════════════════════════════════════════════════════════════════════════
tab1, tab2, tab3, tab4, tab5 = st.tabs([
    "📊 Portfolio Summary",
    "🔴 Delinquency Monitor",
    "📅 Vintage Analysis",
    "⚡ Macro Stress Testing",
    "🚨 Alert Center",
])

with tab1:
    st.header("Portfolio Summary")
    if not latest_m.empty:
        cols = st.columns(7)
        kpis = [
            ("Total Accounts",    f"{len(snapshots[snapshots['snapshot_month']==snapshots['snapshot_month'].max()]):,}", None),
            ("Active Accounts",   f"{len(snapshots[(snapshots['snapshot_month']==snapshots['snapshot_month'].max()) & (snapshots['account_status']=='current')]):,}", None),
            ("30-DPD Rate",       f"{latest_m.get('dpd30_rate',0):.2%}", delta_badge(latest_m.get('dpd30_rate',0), prior_m.get('dpd30_rate',0))),
            ("90-DPD Rate",       f"{latest_m.get('dpd90_rate',0):.2%}", delta_badge(latest_m.get('dpd90_rate',0), prior_m.get('dpd90_rate',0))),
            ("NCO Rate",          f"{latest_m.get('co_rate',0)*12:.2%}", delta_badge(latest_m.get('co_rate',0), prior_m.get('co_rate',0))),
            ("Avg Utilization",   f"{latest_m.get('avg_util',0):.1%}", delta_badge(latest_m.get('avg_util',0), prior_m.get('avg_util',0))),
            ("Portfolio Balance", f"${latest_m.get('total_balance',0)/1e9:.2f}B", None),
        ]
        for col, (label, val, delta) in zip(cols, kpis):
            with col:
                st.metric(label, val, delta)

    st.markdown("---")
    col_a, col_b = st.columns(2)
    with col_a:
        fig = make_subplots(specs=[[{"secondary_y": True}]])
        fig.add_trace(go.Bar(x=monthly["snapshot_month"], y=monthly["n_accounts"],
                             name="Accounts", marker_color="#4299e1", opacity=0.6), secondary_y=False)
        fig.add_trace(go.Scatter(x=monthly["snapshot_month"], y=monthly["dpd30_rate"],
                                 name="30-DPD Rate", line=dict(color="#fc8181", width=2)), secondary_y=True)
        fig.update_layout(title="Monthly Volume & 30-DPD Rate", template=THEME)
        fig.update_yaxes(title_text="Account Count", secondary_y=False)
        fig.update_yaxes(title_text="30-DPD Rate", tickformat=".1%", secondary_y=True)
        st.plotly_chart(fig, use_container_width=True)

    with col_b:
        fig2 = px.area(monthly, x="snapshot_month",
                       y=["dpd30_rate","dpd60_rate","dpd90_rate","co_rate"],
                       labels={"value":"Rate","variable":"Metric"},
                       title="Delinquency Rates Over Time", template=THEME)
        fig2.update_layout(yaxis_tickformat=".1%")
        st.plotly_chart(fig2, use_container_width=True)

    # Sparkline table
    st.subheader("12-Month KPI Trend")
    sparkline_metrics = ["dpd30_rate","dpd90_rate","co_rate","payment_rate","avg_util"]
    if len(monthly) >= 2:
        spark_df = monthly[["snapshot_month"] + sparkline_metrics].tail(12)
        st.dataframe(spark_df.set_index("snapshot_month").style.format({
            "dpd30_rate": "{:.2%}", "dpd90_rate": "{:.2%}",
            "co_rate": "{:.2%}", "payment_rate": "{:.2%}", "avg_util": "{:.2%}",
        }).background_gradient(cmap="RdYlGn_r", axis=0), use_container_width=True)

# ═══════════════════════════════════════════════════════════════════════════
# TAB 2 — Delinquency Monitor
# ═══════════════════════════════════════════════════════════════════════════
with tab2:
    st.header("Delinquency Monitor")

    col1, col2 = st.columns(2)
    with col1:
        sel_metric_dpd = st.selectbox("DPD Metric", ["30-DPD","60-DPD","90-DPD","Charge-Off"])
        metric_col = {"30-DPD":"dpd30_rate","60-DPD":"dpd60_rate","90-DPD":"dpd90_rate","Charge-Off":"co_rate"}[sel_metric_dpd]

    tier_monthly = dff.groupby(["snapshot_month","risk_tier"]).apply(
        lambda g: (g["days_past_due"] >= 30).mean()
    ).reset_index(name="rate")
    tier_monthly["snapshot_month"] = pd.to_datetime(tier_monthly["snapshot_month"])

    fig_tier = px.line(tier_monthly, x="snapshot_month", y="rate", color="risk_tier",
                       title="30-DPD Rate by Risk Tier", template=THEME,
                       color_discrete_map={"Prime":"#68d391","Near-Prime":"#f6e05e","Subprime":"#fc8181"})
    fig_tier.update_layout(yaxis_tickformat=".1%")
    st.plotly_chart(fig_tier, use_container_width=True)

    col_c, col_d = st.columns(2)
    with col_c:
        # State choropleth
        latest_snap = snapshots[snapshots["snapshot_month"] == snapshots["snapshot_month"].max()]
        state_agg = latest_snap.groupby("state").apply(
            lambda g: pd.Series({"co_rate": (g["days_past_due"]>=30).mean(), "count": len(g)})
        ).reset_index()
        fig_map = px.choropleth(state_agg, locations="state", locationmode="USA-states",
                                color="co_rate", scope="usa", color_continuous_scale="RdYlGn_r",
                                title="30-DPD Rate by State (Latest)", template=THEME)
        st.plotly_chart(fig_map, use_container_width=True)

    with col_d:
        # Portfolio composition stacked area
        status_monthly = snapshots[date_mask].groupby(["snapshot_month","account_status"]).size().reset_index(name="count")
        status_pct = status_monthly.copy()
        total_per_month = status_pct.groupby("snapshot_month")["count"].transform("sum")
        status_pct["pct"] = status_pct["count"] / total_per_month
        status_pct["snapshot_month"] = pd.to_datetime(status_pct["snapshot_month"])
        fig_comp = px.area(status_pct, x="snapshot_month", y="pct", color="account_status",
                           title="Portfolio Status Composition", template=THEME)
        fig_comp.update_layout(yaxis_tickformat=".0%")
        st.plotly_chart(fig_comp, use_container_width=True)

    # Roll rate matrix
    st.subheader("Roll Rate Matrix (Latest Month)")
    months_avail = sorted(snapshots["snapshot_month"].unique())
    if len(months_avail) >= 2:
        from src.risk_analytics import compute_roll_rates
        _, prob_matrix = compute_roll_rates(snapshots, months_avail[-2], months_avail[-1])
        if not prob_matrix.empty:
            fig_rr = px.imshow(prob_matrix.values, x=list(prob_matrix.columns),
                               y=list(prob_matrix.index), color_continuous_scale="RdYlGn_r",
                               title="Transition Probability Matrix", template=THEME,
                               text_auto=".1%", aspect="auto")
            st.plotly_chart(fig_rr, use_container_width=True)

# ═══════════════════════════════════════════════════════════════════════════
# TAB 3 — Vintage Analysis
# ═══════════════════════════════════════════════════════════════════════════
with tab3:
    st.header("Vintage Analysis")

    sel_vintage_metric = st.selectbox("Performance Metric", ["charge_off_rate","dpd30_rate","avg_balance"])

    from src.risk_analytics import compute_vintage_analysis
    with st.spinner("Computing vintage analysis..."):
        vintage_df = compute_vintage_analysis(dff, sel_vintage_metric, range(1, 25))

    if not vintage_df.empty:
        fig_vint = px.imshow(vintage_df.fillna(0).values,
                             x=list(vintage_df.columns), y=list(vintage_df.index),
                             color_continuous_scale="RdYlGn_r" if sel_vintage_metric != "avg_balance" else "Blues",
                             title=f"Vintage Analysis — {sel_vintage_metric}",
                             template=THEME, aspect="auto",
                             labels=dict(x="Months on Book", y="Origination Cohort", color=sel_vintage_metric))
        fig_vint.update_layout(height=500)
        st.plotly_chart(fig_vint, use_container_width=True)

        # Comparison mode
        st.subheader("Vintage Comparison")
        all_vintages = list(vintage_df.index)
        sel_v = st.multiselect("Select vintages to compare", all_vintages,
                               default=all_vintages[:3] if len(all_vintages) >= 3 else all_vintages)
        if sel_v:
            comp = vintage_df.loc[sel_v].T
            comp.index = [int(c.split("_")[1]) for c in comp.index]
            fig_comp = px.line(comp.reset_index().melt(id_vars="index"),
                               x="index", y="value", color="vintage_quarter",
                               title="Vintage Performance Curves",
                               labels={"index": "Months on Book", "value": sel_vintage_metric},
                               template=THEME)
            if sel_vintage_metric != "avg_balance":
                fig_comp.update_layout(yaxis_tickformat=".1%")
            st.plotly_chart(fig_comp, use_container_width=True)

# ═══════════════════════════════════════════════════════════════════════════
# TAB 4 — Macro Stress Testing
# ═══════════════════════════════════════════════════════════════════════════
with tab4:
    st.header("Macro Stress Testing")

    from src.stress_testing import run_stress_test, SCENARIOS
    from src.macro_features import build_macro_features

    st.subheader("Custom Scenario Builder")
    col_s1, col_s2, col_s3 = st.columns(3)
    with col_s1:
        unemp_delta = st.slider("Unemployment Δ (pp)", -2.0, 8.0, 0.0, 0.5)
    with col_s2:
        ff_delta = st.slider("Fed Funds Δ (pp)", -1.0, 6.0, 0.0, 0.25)
    with col_s3:
        cpi_delta = st.slider("CPI Δ (pp)", -1.0, 6.0, 0.0, 0.5)

    if not macro_raw.empty:
        macro_wide = macro_raw.pivot(index="date", columns="indicator", values="value").reset_index()
        macro_wide["date"] = pd.to_datetime(macro_wide["date"])
        macro_feat = build_macro_features(macro_wide)

        custom_scenario = {"unemployment_delta": unemp_delta, "fed_funds_delta": ff_delta,
                           "cpi_delta": cpi_delta, "description": "Custom scenario"}
        SCENARIOS["custom"] = custom_scenario

        custom_result = run_stress_test(dff, macro_wide, "custom")

        # Output table
        proj_data = {"Metric": ["30-DPD Rate","90-DPD Rate","CO Rate","Payment Rate"]}
        for horizon_key, label in [("projected_3m","3M"), ("projected_6m","6M"), ("projected_12m","12M")]:
            proj = custom_result.get(horizon_key, {})
            proj_data[label] = [
                f"{proj.get('dpd30_rate',0):.2%}",
                f"{proj.get('dpd90_rate',0):.2%}",
                f"{proj.get('co_rate',0):.2%}",
                f"{proj.get('payment_rate',0):.2%}",
            ]
        st.dataframe(pd.DataFrame(proj_data), use_container_width=True)

        # Preset scenario comparison
        st.subheader("Scenario Comparison")
        if not stress.empty:
            fig_st = go.Figure()
            scenarios_to_show = stress["scenario"].tolist()
            for metric, color in [("dpd30_rate_12m","#fc8181"),("co_rate_12m","#6b46c1")]:
                if metric in stress.columns:
                    fig_st.add_trace(go.Bar(
                        name=metric.replace("_12m","").replace("_"," ").upper(),
                        x=scenarios_to_show, y=stress[metric],
                        marker_color=color, text=[f"{v:.2%}" for v in stress[metric]],
                        textposition="outside",
                    ))
            fig_st.update_layout(barmode="group", title="Scenario Comparison — 12-Month Projections",
                                 template=THEME, yaxis_tickformat=".1%")
            st.plotly_chart(fig_st, use_container_width=True)

            # 12-month projection lines from projected_series
            st.subheader("12-Month Projection Curves")
            sel_scenarios = st.multiselect("Scenarios", stress["scenario"].tolist(),
                                           default=stress["scenario"].tolist()[:3])
            sel_proj_metric = st.selectbox("Metric", ["dpd30_rate","co_rate","payment_rate"])
            fig_proj = go.Figure()
            for _, row in stress[stress["scenario"].isin(sel_scenarios)].iterrows():
                full_result = run_stress_test(dff, macro_wide, row["scenario"])
                series = full_result.get("projected_series", {}).get(sel_proj_metric, [])
                if series:
                    fig_proj.add_trace(go.Scatter(
                        x=list(range(1, len(series)+1)), y=series,
                        mode="lines+markers", name=row["scenario"].replace("_"," ").title(),
                    ))
            fig_proj.update_layout(title=f"12-Month {sel_proj_metric} Projection by Scenario",
                                   xaxis_title="Month", yaxis_title=sel_proj_metric,
                                   yaxis_tickformat=".1%", template=THEME)
            st.plotly_chart(fig_proj, use_container_width=True)
    else:
        st.info("Macro data not yet generated. Run: `python src/macro_data.py`")

# ═══════════════════════════════════════════════════════════════════════════
# TAB 5 — Alert Center
# ═══════════════════════════════════════════════════════════════════════════
with tab5:
    st.header("Alert Center")

    if alerts.empty:
        st.info("No alerts generated yet. Run the monthly pipeline to generate alerts.")
    else:
        col_al1, col_al2, col_al3 = st.columns(3)
        with col_al1:
            n_crit = (alerts["alert_level"] == "CRITICAL").sum()
            st.metric("🔴 Critical Alerts", n_crit)
        with col_al2:
            n_warn = (alerts["alert_level"] == "WARNING").sum()
            st.metric("🟠 Warning Alerts", n_warn)
        with col_al3:
            n_info = (alerts["alert_level"] == "INFO").sum()
            st.metric("🔵 Info Alerts", n_info)

        st.subheader("Active Alerts")
        min_level = st.selectbox("Minimum Alert Level", ["INFO","WARNING","CRITICAL"], index=1)
        level_order = {"INFO":1,"WARNING":2,"CRITICAL":3}
        min_rank = level_order[min_level]
        filtered_alerts = alerts[alerts["alert_level"].map(level_order) >= min_rank].sort_values(
            ["snapshot_month","alert_level"], ascending=[False, False]
        )

        for _, row in filtered_alerts.head(20).iterrows():
            color = {"CRITICAL":"#742a2a","WARNING":"#7b341e","INFO":"#1a365d"}.get(row["alert_level"],"#2d3748")
            badge = {"CRITICAL":"🔴","WARNING":"🟠","INFO":"🔵"}.get(row["alert_level"],"⚪")
            st.markdown(
                f'<div style="background:{color};border-radius:6px;padding:10px;margin:4px 0;">'
                f'<b>{badge} {row["alert_level"]}</b> — '
                f'<b>{row.get("metric_name", row["metric"])}</b> | '
                f'{str(row["snapshot_month"])[:7]}<br>'
                f'<small>{row.get("description","")}</small></div>',
                unsafe_allow_html=True,
            )

        # Alert history timeline
        st.subheader("Alert History")
        alert_counts = alerts.groupby(["snapshot_month","alert_level"]).size().reset_index(name="count")
        fig_hist = px.bar(alert_counts, x="snapshot_month", y="count", color="alert_level",
                          barmode="stack", title="Alert History by Month",
                          color_discrete_map={"CRITICAL":"#fc8181","WARNING":"#f6ad55","INFO":"#63b3ed"},
                          template=THEME)
        st.plotly_chart(fig_hist, use_container_width=True)

        # Metric drill-down
        st.subheader("Metric Drill-Down")
        if "metric" in alerts.columns:
            sel_metric_alert = st.selectbox("Select metric", alerts["metric"].unique().tolist())
            metric_data = alerts[alerts["metric"] == sel_metric_alert].sort_values("snapshot_month")

            if not metric_data.empty:
                fig_drill = go.Figure()
                fig_drill.add_trace(go.Scatter(
                    x=metric_data["snapshot_month"], y=metric_data["current_value"],
                    mode="lines+markers", name="Current Value", line=dict(color="#63b3ed", width=2)
                ))
                fig_drill.add_trace(go.Scatter(
                    x=metric_data["snapshot_month"], y=metric_data["rolling_mean"],
                    mode="lines", name="Rolling Mean", line=dict(color="white", width=1, dash="dash")
                ))
                upper = metric_data["rolling_mean"] + 2 * metric_data["rolling_std"]
                lower = metric_data["rolling_mean"] - 2 * metric_data["rolling_std"]
                fig_drill.add_trace(go.Scatter(
                    x=list(metric_data["snapshot_month"]) + list(metric_data["snapshot_month"])[::-1],
                    y=list(upper) + list(lower)[::-1],
                    fill="toself", fillcolor="rgba(255,255,255,0.1)",
                    line=dict(color="rgba(0,0,0,0)"), name="±2σ Band",
                ))
                fig_drill.update_layout(title=f"{sel_metric_alert} — 12-Month History with Alert Bands",
                                        template=THEME, yaxis_tickformat=".3f")
                st.plotly_chart(fig_drill, use_container_width=True)
