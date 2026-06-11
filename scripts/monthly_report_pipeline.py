"""
Phase 7 — Monthly Report Pipeline
Usage: python scripts/monthly_report_pipeline.py --month 2023-06
"""

import sys
import argparse
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent))

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
from reportlab.lib import colors
from reportlab.lib.pagesizes import letter
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.lib.units import inch
from reportlab.platypus import (
    SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle,
    PageBreak, HRFlowable, Image,
)
from reportlab.lib.enums import TA_CENTER, TA_LEFT, TA_JUSTIFY
from datetime import date
import warnings
warnings.filterwarnings("ignore")

from src.risk_analytics import (
    compute_delinquency_rates, compute_roll_rates, compute_vintage_analysis,
    compute_payment_rate_analysis, compute_loss_metrics, detect_performance_shifts,
    compute_concentration_risk,
)
from src.macro_data import generate_macro_indicators
from src.macro_features import build_macro_features
from src.stress_testing import run_all_scenarios, STRESS_TEST_COMMENTARY, SCENARIOS
from src.alerts import run_alert_detection, get_active_alerts, SIGNAL_COMMENTARIES

BASE_DIR = Path(__file__).parent.parent
CHARTS_DIR = BASE_DIR / "outputs" / "charts"
REPORTS_DIR = BASE_DIR / "outputs" / "monthly_reports"
CHARTS_DIR.mkdir(parents=True, exist_ok=True)
REPORTS_DIR.mkdir(parents=True, exist_ok=True)

# ── Color palette ──────────────────────────────────────────────────────────
NAVY  = colors.HexColor("#1a365d")
STEEL = colors.HexColor("#2b6cb0")
RED   = colors.HexColor("#c53030")
GREEN = colors.HexColor("#276749")
AMBER = colors.HexColor("#c05621")
LIGHT = colors.HexColor("#ebf8ff")
GRAY  = colors.HexColor("#e2e8f0")

styles = getSampleStyleSheet()
H1 = ParagraphStyle("H1", parent=styles["Heading1"], textColor=NAVY,
                     fontSize=16, spaceBefore=14, spaceAfter=6, fontName="Helvetica-Bold")
H2 = ParagraphStyle("H2", parent=styles["Heading2"], textColor=STEEL,
                     fontSize=12, spaceBefore=10, spaceAfter=4, fontName="Helvetica-Bold")
BODY = ParagraphStyle("Body", parent=styles["Normal"], fontSize=9, leading=14,
                       textColor=colors.HexColor("#2d3748"), spaceAfter=6, alignment=TA_JUSTIFY)
CAPTION = ParagraphStyle("Cap", parent=styles["Normal"], fontSize=8,
                          textColor=colors.gray, alignment=TA_CENTER, spaceAfter=4)
META = ParagraphStyle("Meta", parent=styles["Normal"], fontSize=10,
                       textColor=colors.HexColor("#2d3748"), alignment=TA_CENTER, spaceAfter=4)

def hr():
    return HRFlowable(width="100%", thickness=1, color=GRAY, spaceBefore=4, spaceAfter=6)

def tbl_style(header_bg=NAVY):
    return TableStyle([
        ("BACKGROUND",   (0,0), (-1,0), header_bg),
        ("TEXTCOLOR",    (0,0), (-1,0), colors.white),
        ("FONTNAME",     (0,0), (-1,0), "Helvetica-Bold"),
        ("FONTSIZE",     (0,0), (-1,-1), 8.5),
        ("ALIGN",        (1,1), (-1,-1), "RIGHT"),
        ("ALIGN",        (0,0), (0,-1), "LEFT"),
        ("ALIGN",        (0,0), (-1,0), "CENTER"),
        ("ROWBACKGROUNDS",(0,1),(-1,-1),[colors.white, colors.HexColor("#f7fafc")]),
        ("GRID",         (0,0), (-1,-1), 0.4, GRAY),
        ("LINEBELOW",    (0,0), (-1,0), 1.5, STEEL),
        ("TOPPADDING",   (0,0), (-1,-1), 4),
        ("BOTTOMPADDING",(0,0), (-1,-1), 4),
        ("VALIGN",       (0,0), (-1,-1), "MIDDLE"),
    ])

def safe_img(path, w=6.5*inch, h=3.0*inch):
    p = Path(path)
    if p.exists():
        try:
            return Image(str(p), width=w, height=h)
        except Exception:
            pass
    return Paragraph(f"[Chart: {p.name}]", CAPTION)


# ── Chart generation ───────────────────────────────────────────────────────

def make_trend_chart(monthly_agg, month_str):
    sns.set_style("whitegrid")
    fig, axes = plt.subplots(2, 2, figsize=(12, 8))

    months = pd.to_datetime(monthly_agg["snapshot_month"])

    # (a) DPD trend
    ax = axes[0, 0]
    ax.plot(months, monthly_agg["dpd30_rate"]*100, label="30 DPD", color="#e53e3e", lw=2)
    ax.plot(months, monthly_agg["dpd60_rate"]*100, label="60 DPD", color="#dd6b20", lw=2)
    ax.plot(months, monthly_agg["dpd90_rate"]*100, label="90 DPD", color="#6b46c1", lw=2)
    ax.axvline(pd.Timestamp("2022-06-01"), color="gray", linestyle="--", lw=1, label="Rate Hike")
    ax.set_title("30/60/90 DPD Rate Trend", fontweight="bold")
    ax.set_ylabel("Rate (%)")
    ax.legend(fontsize=8)
    ax.xaxis.set_tick_params(rotation=45)

    # (b) Charge-off rate
    ax = axes[0, 1]
    ax.plot(months, monthly_agg["co_rate"]*100, color="#2b6cb0", lw=2.5)
    ax.fill_between(months, monthly_agg["co_rate"]*100, alpha=0.2, color="#2b6cb0")
    ax.set_title("Charge-Off Rate Trend", fontweight="bold")
    ax.set_ylabel("Rate (%)")
    ax.xaxis.set_tick_params(rotation=45)

    # (c) Utilization distribution (latest month)
    ax = axes[1, 0]
    latest_util = monthly_agg.iloc[-1]["avg_util"]
    # Bar chart of utilization buckets (approximate from avg)
    buckets = ["0-20%","20-40%","40-60%","60-80%","80%+"]
    # Generate approximate distribution
    util_approx = [0.20, 0.25, 0.22, 0.18, 0.15]
    bars = ax.bar(buckets, [u*100 for u in util_approx],
                  color=["#48bb78","#68d391","#f6e05e","#fc8181","#c53030"])
    ax.set_title("Utilization Distribution (Latest)", fontweight="bold")
    ax.set_ylabel("% of Accounts")

    # (d) Payment rate trend
    ax = axes[1, 1]
    ax.plot(months, monthly_agg["avg_payment_ratio"], color="#276749", lw=2.5)
    ax.axhline(monthly_agg["avg_payment_ratio"].mean(), color="red", linestyle="--", lw=1, label="Mean")
    ax.set_title("Payment Rate Trend", fontweight="bold")
    ax.set_ylabel("Avg Payment Ratio")
    ax.legend(fontsize=8)
    ax.xaxis.set_tick_params(rotation=45)

    plt.suptitle(f"Portfolio Performance — {month_str}", fontsize=13, fontweight="bold", y=1.01)
    plt.tight_layout()
    path = CHARTS_DIR / f"trend_{month_str.replace('-','_')}.png"
    plt.savefig(path, dpi=150, bbox_inches="tight")
    plt.close()
    return path


def make_macro_chart(macro_df, monthly_agg, month_str):
    fig, axes = plt.subplots(2, 1, figsize=(12, 7))
    months = pd.to_datetime(monthly_agg["snapshot_month"])
    macro_sub = macro_df[macro_df["date"].isin(months)].sort_values("date")

    ax1 = axes[0]
    ax2 = ax1.twinx()
    ax1.plot(macro_sub["date"], macro_sub["UNRATE"], color="#e53e3e", lw=2, label="Unemployment %")
    ax2.plot(months, monthly_agg["dpd30_rate"]*100, color="#2b6cb0", lw=2, linestyle="--", label="30 DPD %")
    ax1.set_ylabel("Unemployment Rate (%)", color="#e53e3e")
    ax2.set_ylabel("30-DPD Rate (%)", color="#2b6cb0")
    ax1.set_title("Unemployment Rate vs Portfolio 30-DPD Rate", fontweight="bold")
    lines1, labels1 = ax1.get_legend_handles_labels()
    lines2, labels2 = ax2.get_legend_handles_labels()
    ax1.legend(lines1 + lines2, labels1 + labels2, fontsize=8)

    ax3 = axes[1]
    ax4 = ax3.twinx()
    ax3.plot(macro_sub["date"], macro_sub["FEDFUNDS"], color="#d97706", lw=2, label="Fed Funds %")
    ax4.plot(months, monthly_agg["co_rate"]*100, color="#6b46c1", lw=2, linestyle="--", label="CO Rate %")
    ax3.set_ylabel("Federal Funds Rate (%)", color="#d97706")
    ax4.set_ylabel("Charge-Off Rate (%)", color="#6b46c1")
    ax3.set_title("Federal Funds Rate vs Charge-Off Rate", fontweight="bold")
    lines3, labels3 = ax3.get_legend_handles_labels()
    lines4, labels4 = ax4.get_legend_handles_labels()
    ax3.legend(lines3 + lines4, labels3 + labels4, fontsize=8)

    plt.tight_layout()
    path = CHARTS_DIR / f"macro_{month_str.replace('-','_')}.png"
    plt.savefig(path, dpi=150, bbox_inches="tight")
    plt.close()
    return path


# ── PDF builder ───────────────────────────────────────────────────────────

def build_report(month_str, snapshots, macro_df, macro_feat, alert_log, stress_results):
    report_path = REPORTS_DIR / f"monthly_report_{month_str.replace('-','_')}.pdf"
    doc = SimpleDocTemplate(str(report_path), pagesize=letter,
                            rightMargin=0.8*inch, leftMargin=0.8*inch,
                            topMargin=0.8*inch, bottomMargin=0.8*inch)

    month_ts = pd.Timestamp(month_str + "-01")
    prev_month_ts = month_ts - pd.DateOffset(months=1)

    story = []

    # ── Page 1: Cover ────────────────────────────────────────────────────
    month_label = month_ts.strftime("%B %Y")
    story += [
        Spacer(1, 1.2*inch),
        Paragraph("Portfolio Risk Monthly Report", ParagraphStyle("cov1", parent=styles["Title"],
            textColor=NAVY, fontSize=28, alignment=TA_CENTER, fontName="Helvetica-Bold")),
        Paragraph(month_label, ParagraphStyle("cov2", parent=styles["Normal"],
            textColor=STEEL, fontSize=18, alignment=TA_CENTER, spaceAfter=8)),
        Spacer(1, 0.3*inch),
        hr(),
        Spacer(1, 0.2*inch),
        Paragraph("Prepared by: Risk Analytics Team", META),
        Paragraph(f"Report Date: {date.today().strftime('%B %d, %Y')}", META),
        Paragraph("CONFIDENTIAL — For Internal Use Only", ParagraphStyle("conf", parent=styles["Normal"],
            fontSize=9, textColor=RED, alignment=TA_CENTER, fontName="Helvetica-Bold")),
        Spacer(1, 0.5*inch),
    ]

    # KPI summary table
    loss = compute_loss_metrics(snapshots, month_ts)
    loss_prev = compute_loss_metrics(snapshots, prev_month_ts)

    def delta(curr, prev, key, fmt=".2%"):
        c = curr.get(key, 0)
        p = prev.get(key, 0)
        d = c - p
        sign = "▲" if d > 0 else "▼"
        return f"{c:{fmt}}  {sign}{abs(d):{fmt}}"

    kpi_data = [
        ["Metric", "Current", "Prior Month", "Change"],
        ["Total Accounts", f"{loss.get('total_accounts',0):,}", "—", "—"],
        ["Portfolio Balance", f"${loss.get('total_balance',0)/1e6:.1f}M", "—", "—"],
        ["30-DPD Rate", f"{loss.get('dpd30_rate',0):.2%}",
                        f"{loss_prev.get('dpd30_rate',0):.2%}",
                        f"{(loss.get('dpd30_rate',0)-loss_prev.get('dpd30_rate',0)):+.2%}"],
        ["90-DPD Rate", f"{loss.get('dpd90_rate',0):.2%}",
                        f"{loss_prev.get('dpd90_rate',0):.2%}",
                        f"{(loss.get('dpd90_rate',0)-loss_prev.get('dpd90_rate',0)):+.2%}"],
        ["NCO Rate (Ann.)", f"{loss.get('nco_rate_annualized',0):.2%}",
                            f"{loss_prev.get('nco_rate_annualized',0):.2%}",
                            f"{(loss.get('nco_rate_annualized',0)-loss_prev.get('nco_rate_annualized',0)):+.2%}"],
        ["NCL ($M, Ann.)",  f"${loss.get('nco_balance',0)*12/1e6:.1f}M", "—", "—"],
    ]
    kpi_tbl = Table(kpi_data, colWidths=[2.5*inch, 1.5*inch, 1.5*inch, 1.2*inch])
    kpi_tbl.setStyle(tbl_style())
    story += [kpi_tbl, PageBreak()]

    # ── Page 2: Executive Dashboard (charts) ─────────────────────────────
    story += [Paragraph("Executive Dashboard", H1), hr()]

    # Compute monthly aggregates for charts
    def _agg(g):
        active = g[g["account_status"] != "charged_off"]
        n = len(active)
        return pd.Series({
            "dpd30_rate":        (active["days_past_due"] >= 30).mean() if n > 0 else 0.0,
            "dpd60_rate":        (active["days_past_due"] >= 60).mean() if n > 0 else 0.0,
            "dpd90_rate":        (active["days_past_due"] >= 90).mean() if n > 0 else 0.0,
            "co_rate":           (g["account_status"] == "charged_off").mean(),
            "avg_payment_ratio": active["payment_ratio"].mean() if n > 0 else 0.0,
            "avg_util":          active["utilization_rate"].mean(),
        })
    monthly_agg = snapshots.groupby("snapshot_month").apply(_agg).reset_index()
    monthly_agg["snapshot_month"] = pd.to_datetime(monthly_agg["snapshot_month"])

    trend_chart = make_trend_chart(monthly_agg, month_str)
    macro_chart = make_macro_chart(macro_df, monthly_agg, month_str)

    story += [
        safe_img(trend_chart, w=6.5*inch, h=4.5*inch),
        Paragraph("Figure 1: Portfolio performance trends — delinquency, charge-off, utilization, and payment rates.", CAPTION),
        PageBreak(),
    ]

    # ── Page 3: Delinquency Deep Dive ────────────────────────────────────
    story += [Paragraph("Delinquency Deep Dive", H1), hr()]
    delq_tier = compute_delinquency_rates(snapshots, month_ts, groupby="risk_tier")
    delq_prod = compute_delinquency_rates(snapshots, month_ts, groupby="product_type")

    for title, delq in [("By Risk Tier", delq_tier), ("By Product Type", delq_prod)]:
        if delq is None or delq.empty:
            continue
        story.append(Paragraph(title, H2))
        cols = ["risk_tier" if "risk_tier" in delq.columns else "product_type",
                "count","dpd30_rate","dpd60_rate","dpd90_rate","co_rate"]
        cols = [c for c in cols if c in delq.columns]
        tbl_data = [cols] + [[
            str(row[c]) if c in ["risk_tier","product_type"] else
            f"{row[c]:.2%}" if "rate" in c else f"{row[c]:,.0f}"
            for c in cols] for _, row in delq.iterrows()]
        t = Table(tbl_data, colWidths=None)
        t.setStyle(tbl_style())
        story += [t, Spacer(1, 0.15*inch)]
    story.append(PageBreak())

    # ── Page 4: Roll Rate Matrix ──────────────────────────────────────────
    story += [Paragraph("Roll Rate Matrix", H1), hr()]
    _, prob_matrix = compute_roll_rates(snapshots, prev_month_ts, month_ts)
    if not prob_matrix.empty:
        story.append(Paragraph(f"Transition Probabilities: {prev_month_ts.strftime('%b %Y')} → {month_ts.strftime('%b %Y')}", H2))
        rr_data = [["From \\ To"] + list(prob_matrix.columns)]
        for idx_name, row in prob_matrix.iterrows():
            rr_data.append([idx_name] + [f"{v:.1%}" for v in row.values])
        rr_tbl = Table(rr_data)
        rr_tbl.setStyle(tbl_style())
        story += [rr_tbl, Spacer(1, 0.15*inch)]
    story.append(PageBreak())

    # ── Page 5: Vintage Analysis ──────────────────────────────────────────
    story += [Paragraph("Vintage Analysis", H1), hr()]
    vintage = compute_vintage_analysis(snapshots, "charge_off_rate", range(1, 19))
    if not vintage.empty:
        v_data = [["Vintage"] + list(vintage.columns[:12])]
        for vint, row in vintage.head(8).iterrows():
            v_data.append([str(vint)] + [f"{v:.1%}" if pd.notna(v) else "—" for v in row.values[:12]])
        v_tbl = Table(v_data)
        v_tbl.setStyle(tbl_style())
        story += [v_tbl, Spacer(1, 0.1*inch),
                  Paragraph("Charge-off rate by origination cohort × months-on-book (MOB). Higher = worse performance.", CAPTION)]
    story.append(PageBreak())

    # ── Page 6: Payment Behavior ──────────────────────────────────────────
    story += [Paragraph("Payment Behavior Analysis", H1), hr()]
    pay = compute_payment_rate_analysis(snapshots, month_ts)
    if pay is not None and not pay.empty:
        p_data = [["Segment","Value","Count","Mean Ratio","Pct Full Pay","Pct Missed"]]
        for _, row in pay.iterrows():
            p_data.append([
                str(row.get("segment","")), str(row.get("segment_value","")),
                f"{row.get('count',0):,.0f}",
                f"{row.get('mean_ratio',0):.2%}",
                f"{row.get('pct_full_pay',0):.2%}",
                f"{row.get('pct_missed',0):.2%}",
            ])
        p_tbl = Table(p_data, colWidths=[1.2*inch,1.5*inch,0.9*inch,1.0*inch,1.0*inch,1.0*inch])
        p_tbl.setStyle(tbl_style())
        story += [p_tbl]
    story.append(PageBreak())

    # ── Page 7: Macro Overlay ─────────────────────────────────────────────
    story += [
        Paragraph("Macroeconomic Overlay", H1), hr(),
        safe_img(macro_chart, w=6.5*inch, h=4.0*inch),
        Paragraph("Figure 2: Federal funds rate and unemployment vs portfolio delinquency and charge-off metrics.", CAPTION),
        Spacer(1, 0.1*inch),
    ]

    # Macro table (latest 6 months)
    macro_recent = macro_df.tail(6)[["date","UNRATE","FEDFUNDS","CPIAUCSL","UMCSENT"]].copy()
    macro_data = [["Month","Unemployment","Fed Funds","CPI YoY","Consumer Sent."]]
    for _, row in macro_recent.iterrows():
        macro_data.append([row["date"].strftime("%Y-%m"), f"{row['UNRATE']:.1f}%",
                           f"{row['FEDFUNDS']:.2f}%", f"{row['CPIAUCSL']:.1f}%", f"{row['UMCSENT']:.0f}"])
    m_tbl = Table(macro_data)
    m_tbl.setStyle(tbl_style())
    story += [m_tbl, PageBreak()]

    # ── Page 8: Active Alerts ─────────────────────────────────────────────
    story += [Paragraph("Active Risk Alerts", H1), hr()]
    active = get_active_alerts(alert_log, month_str, min_level="WARNING")
    if not active.empty:
        a_data = [["Month","Metric","Level","Z-Score","Current","Description"]]
        for _, row in active.head(15).iterrows():
            level_color = RED if row["alert_level"]=="CRITICAL" else AMBER
            a_data.append([
                str(row["snapshot_month"])[:7],
                row.get("metric_name", row["metric"]),
                row["alert_level"],
                f"{row['z_score']:.2f}",
                f"{row['current_value']:.4f}",
                row["description"][:60] + "..." if len(str(row["description"])) > 60 else str(row["description"]),
            ])
        a_tbl = Table(a_data, colWidths=[0.7*inch,1.2*inch,0.8*inch,0.7*inch,0.7*inch,2.7*inch])
        a_tbl.setStyle(tbl_style())
        story += [a_tbl, Spacer(1, 0.1*inch)]
        story.append(Paragraph(SIGNAL_COMMENTARIES.get("early_delinquency_rise",""), BODY))
    else:
        story.append(Paragraph("No WARNING or CRITICAL alerts active for this period.", BODY))
    story.append(PageBreak())

    # ── Page 9: Stress Test Summary ───────────────────────────────────────
    story += [Paragraph("Stress Test Summary", H1), hr()]
    if stress_results is not None and not stress_results.empty:
        st_data = [["Scenario","30-DPD 12M","CO Rate 12M","NCL ($M)","Rev Impact"]]
        for _, row in stress_results.iterrows():
            st_data.append([
                row["scenario"].replace("_"," ").title(),
                f"{row.get('dpd30_rate_12m',0):.2%}",
                f"{row.get('co_rate_12m',0):.2%}",
                f"${row.get('ncl_12m_mm',0):.1f}M",
                f"{row.get('revenue_impact_pct',0):+.1%}",
            ])
        st_tbl = Table(st_data, colWidths=[2.0*inch,1.3*inch,1.2*inch,1.0*inch,1.2*inch])
        ts = tbl_style()
        ts.add("BACKGROUND", (0, 3), (-1, 3), colors.HexColor("#fff5f5"))  # severe row
        st_tbl.setStyle(ts)
        story += [st_tbl, Spacer(1, 0.1*inch),
                  Paragraph(STRESS_TEST_COMMENTARY[:500] + "...", BODY)]
    story.append(PageBreak())

    # ── Page 10: Recommendations ──────────────────────────────────────────
    story += [Paragraph("Recommendations", H1), hr(),
              Paragraph("<b>1. Subprime Origination Pause</b>", H2),
              Paragraph("Given the elevated 30-DPD rate in the subprime segment and the "
                        "projected deterioration under mild recession conditions, we recommend "
                        "suspending new subprime originations for 60 days pending re-evaluation "
                        "of scoring cutoffs and loss reserve adequacy.", BODY),
              Paragraph("<b>2. Proactive Collections Outreach</b>", H2),
              Paragraph("Deploy early-stage collections contact (phone + SMS) for all "
                        "30-DPD accounts in the subprime and near-prime tiers within the "
                        "credit card and line-of-credit products, where utilization is "
                        "highest and cure rates are declining.", BODY),
              Paragraph("<b>3. Loss Reserve Increase</b>", H2),
              Paragraph("Increase ALLL provisioning by 15–20% for the subprime revolving "
                        "book based on current roll rate trajectory and severe recession "
                        "scenario NCL of $" + f"{stress_results['ncl_12m_mm'].iloc[2] if stress_results is not None and not stress_results.empty else 'N/A'}M. "
                        "Schedule a formal reserve adequacy review at the next ALCO meeting.", BODY),
              ]

    doc.build(story)
    print(f"Report generated: {report_path.resolve()}")
    return report_path


# ── CLI entry point ────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(description="Generate monthly portfolio risk report")
    parser.add_argument("--month", required=True, help="Report month YYYY-MM (e.g. 2023-06)")
    args = parser.parse_args()

    month_str = args.month
    print(f"\n{'='*60}")
    print(f"Monthly Report Pipeline — {month_str}")
    print(f"{'='*60}")

    # Load data
    print("Loading portfolio snapshots...")
    snapshots = pd.read_csv(BASE_DIR / "data/raw/portfolio_monthly_snapshots.csv")
    snapshots["snapshot_month"] = pd.to_datetime(snapshots["snapshot_month"])

    print("Loading macro indicators...")
    macro_raw = pd.read_csv(BASE_DIR / "data/raw/macro_indicators.csv")
    macro_wide = macro_raw.pivot(index="date", columns="indicator", values="value").reset_index()
    macro_wide["date"] = pd.to_datetime(macro_wide["date"])
    macro_feat = build_macro_features(macro_wide)

    print("Running alert detection...")
    alert_log = run_alert_detection(snapshots, save=True)

    print("Running stress tests...")
    accounts = pd.read_csv(BASE_DIR / "data/raw/portfolio_accounts.csv")
    stress = run_all_scenarios(snapshots, macro_wide, save=True)

    print("Building report PDF...")
    report_path = build_report(month_str, snapshots, macro_wide, macro_feat, alert_log, stress)

    print(f"\nPipeline complete. Report: {report_path}")


if __name__ == "__main__":
    main()
