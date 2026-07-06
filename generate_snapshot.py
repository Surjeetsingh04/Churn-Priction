"""
ChurnIQ - Fast Static Snapshot Generator
--------------------------------------------
Generates a single, self-contained HTML file with the key Executive Overview
charts and KPIs — no Streamlit, no Python server, no login, no per-interaction
reruns. Opens instantly in any browser (double-click the file, or serve it
with any static file server).

This exists because Streamlit's model (rerun the whole script on every
interaction, keep a live Python process per session) is great for an
interactive, authenticated, multi-user app — but it is fundamentally never
going to be as fast as a static file for the common case of "I just want to
glance at the current numbers." This script produces exactly that: a fast,
read-only snapshot of the latest scored data, regenerated whenever you want
a fresh copy.

Usage:
    python generate_snapshot.py
    # then open churniq_snapshot.html directly in a browser, or:
    python -m http.server 8000
    # and visit http://localhost:8000/churniq_snapshot.html
"""

import json
from pathlib import Path
from datetime import datetime

import pandas as pd
import plotly.express as px
import plotly.io as pio

BASE_DIR = Path(__file__).resolve().parent
PROCESSED_DIR = BASE_DIR / "data" / "processed"
MODEL_DIR = BASE_DIR / "models"
OUTPUT_PATH = BASE_DIR / "churniq_snapshot.html"

RISK_COLORS = {"Low Risk": "#16a34a", "Medium Risk": "#d97706", "High Risk": "#dc2626"}


def _fig_to_div(fig, include_js=False) -> str:
    return pio.to_html(fig, include_plotlyjs=include_js, full_html=False,
                        config={"displaylogo": False})


def build_snapshot() -> str:
    pred_path = PROCESSED_DIR / "predictions_latest.csv"
    if not pred_path.exists():
        raise FileNotFoundError(
            "No predictions found. Run `python train_pipeline.py` first to generate them."
        )
    df = pd.read_csv(pred_path)

    metrics = {}
    metrics_path = MODEL_DIR / "metrics.json"
    if metrics_path.exists():
        with open(metrics_path) as f:
            metrics = json.load(f)

    global_imp = None
    imp_path = PROCESSED_DIR / "global_feature_importance.csv"
    if imp_path.exists():
        global_imp = pd.read_csv(imp_path)

    # --- KPIs ---
    total = len(df)
    churn_rate = df["predicted_churn"].mean()
    high_risk = (df["risk_segment"] == "High Risk").sum()
    clv_at_risk = df.loc[df["risk_segment"] != "Low Risk", "CLV_Estimate"].sum()
    auc = metrics.get("roc_auc")

    # --- Charts — each becomes its own <div>, plotly.js is loaded ONCE via CDN
    #     on the first chart and reused (via include_plotlyjs=False) on the rest,
    #     so the whole page stays a single lightweight file. ---
    risk_counts = df["risk_segment"].value_counts().reindex(
        ["Low Risk", "Medium Risk", "High Risk"]).fillna(0)
    fig1 = px.bar(x=risk_counts.index, y=risk_counts.values, color=risk_counts.index,
                  color_discrete_map=RISK_COLORS, labels={"x": "", "y": "Customers"},
                  title="Risk Distribution")
    fig1.update_layout(showlegend=False, plot_bgcolor="white", height=360)

    contract_churn = df.groupby("Contract")["predicted_churn"].mean().sort_values(ascending=False)
    fig2 = px.pie(values=contract_churn.values, names=contract_churn.index, hole=0.5,
                  title="Churn by Contract Type",
                  color_discrete_sequence=px.colors.sequential.Sunsetdark)
    fig2.update_layout(height=360)

    fig3 = px.histogram(df, x="churn_probability", nbins=30, color="risk_segment",
                        color_discrete_map=RISK_COLORS, title="Churn Probability Distribution")
    fig3.update_layout(plot_bgcolor="white", height=360)

    clv_by_seg = df.groupby("risk_segment")["CLV_Estimate"].sum().reindex(
        ["Low Risk", "Medium Risk", "High Risk"]).fillna(0)
    fig4 = px.bar(x=clv_by_seg.index, y=clv_by_seg.values, color=clv_by_seg.index,
                  color_discrete_map=RISK_COLORS, labels={"x": "", "y": "CLV ($)"},
                  title="CLV at Risk by Segment")
    fig4.update_layout(showlegend=False, plot_bgcolor="white", height=360)

    chart_divs = [
        _fig_to_div(fig1, include_js="cdn"),
        _fig_to_div(fig2),
        _fig_to_div(fig3),
        _fig_to_div(fig4),
    ]

    driver_div = ""
    if global_imp is not None:
        fig5 = px.bar(global_imp.sort_values("importance").head(15), x="importance", y="feature",
                      orientation="h", color="importance", color_continuous_scale="Reds",
                      title="Top Churn Drivers (Global SHAP Importance)")
        fig5.update_layout(coloraxis_showscale=False, plot_bgcolor="white", height=420)
        driver_div = _fig_to_div(fig5)

    generated_at = datetime.now().strftime("%B %d, %Y at %I:%M %p")
    auc_kpi = (f'<div class="kpi"><div class="label">Model ROC-AUC</div>'
               f'<div class="value">{auc:.3f}</div></div>') if auc else ""

    chart_cards = "".join(f'<div class="card">{div}</div>' for div in chart_divs)
    driver_card = f'<div class="card full">{driver_div}</div>' if driver_div else ""

    html = f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<title>ChurnIQ — Snapshot Report</title>
<meta name="viewport" content="width=device-width, initial-scale=1">
<style>
  * {{ box-sizing: border-box; }}
  body {{
    font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif;
    background: #f8fafc; margin: 0; padding: 2rem; color: #111827;
  }}
  .wrap {{ max-width: 1200px; margin: 0 auto; }}
  .hero {{
    background: linear-gradient(135deg, #6366f1, #ec4899);
    border-radius: 16px; padding: 1.6rem 2rem; color: white; margin-bottom: 1.5rem;
  }}
  .hero h1 {{ margin: 0; font-size: 1.8rem; }}
  .hero p {{ margin: 0.3rem 0 0 0; opacity: 0.92; }}
  .kpis {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(200px, 1fr)); gap: 1rem; margin-bottom: 1.5rem; }}
  .kpi {{ background: white; border: 1px solid #e2e8f0; border-radius: 14px; padding: 1.1rem 1.3rem; }}
  .kpi .label {{ color: #64748b; font-size: 0.85rem; font-weight: 500; }}
  .kpi .value {{ font-size: 1.6rem; font-weight: 800; margin-top: 0.2rem; }}
  .grid {{ display: grid; grid-template-columns: 1fr 1fr; gap: 1.2rem; }}
  .card {{ background: white; border: 1px solid #e2e8f0; border-radius: 14px; padding: 0.8rem; overflow: hidden; }}
  .full {{ grid-column: 1 / -1; margin-top: 1.2rem; }}
  footer {{ text-align: center; color: #94a3b8; font-size: 0.8rem; margin-top: 2rem; }}
  @media (max-width: 800px) {{ .grid {{ grid-template-columns: 1fr; }} }}
</style>
</head>
<body>
<div class="wrap">
  <div class="hero">
    <h1>📡 ChurnIQ — Snapshot Report</h1>
    <p>A fast, static read-only view — no login, no server round-trips. Generated {generated_at}.</p>
  </div>

  <div class="kpis">
    <div class="kpi"><div class="label">Total Customers</div><div class="value">{total:,}</div></div>
    <div class="kpi"><div class="label">Predicted Churn Rate</div><div class="value">{churn_rate:.1%}</div></div>
    <div class="kpi"><div class="label">High-Risk Customers</div><div class="value" style="color:#dc2626;">{high_risk:,}</div></div>
    <div class="kpi"><div class="label">CLV at Risk</div><div class="value">${clv_at_risk:,.0f}</div></div>
    {auc_kpi}
  </div>

  <div class="grid">
    {chart_cards}
  </div>

  {driver_card}

  <footer>ChurnIQ Snapshot — regenerate anytime with <code>python generate_snapshot.py</code></footer>
</div>
</body>
</html>"""
    return html


def main():
    html = build_snapshot()
    OUTPUT_PATH.write_text(html, encoding="utf-8")
    print(f"✅ Snapshot generated: {OUTPUT_PATH}")
    print(f"   Open it directly in a browser, or run: python -m http.server 8000")


if __name__ == "__main__":
    main()
