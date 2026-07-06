"""
ChurnIQ - Interactive Streamlit Dashboard
----------------------------------------------
Run with:  streamlit run app.py
"""

import sys
from pathlib import Path
from datetime import datetime
from io import BytesIO

import joblib
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

BASE_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(BASE_DIR))

# Load .env if present (Google OAuth / DB / SMTP config)
try:
    from dotenv import load_dotenv
    load_dotenv(BASE_DIR / ".env")
except ImportError:
    pass

from src import model as model_mod, explainability, auth, user_data
from src.auth_ui import render_auth_page
from src.single_predict import predict_single_customer, REQUIRED_FIELDS
from src import batch_predict

PROCESSED_DIR = BASE_DIR / "data" / "processed"
MODEL_DIR = BASE_DIR / "models"

st.set_page_config(
    page_title="ChurnIQ | Customer Churn Intelligence",
    page_icon="📡",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ---------------------------------------------------------------------------
# Global styling — modern SaaS look
# ---------------------------------------------------------------------------
st.markdown("""
<style>
:root {
    --brand-1: #6366f1;
    --brand-2: #ec4899;
}
.stApp { background-color: #f8fafc; }

section[data-testid="stSidebar"] {
    background: linear-gradient(180deg, #111827 0%, #1f2937 100%);
}
/* Text on the dark sidebar background should be light — cover BOTH the classic
   <label> tag AND the newer stWidgetLabel testid so this works across
   Streamlit versions, plus every text-bearing element we know Streamlit renders
   raw (not inside a themed input box). */
section[data-testid="stSidebar"] label,
section[data-testid="stSidebar"] p,
section[data-testid="stSidebar"] span,
section[data-testid="stSidebar"] .stMarkdown,
section[data-testid="stSidebar"] [data-testid="stMarkdownContainer"],
section[data-testid="stSidebar"] [data-testid="stWidgetLabel"],
section[data-testid="stSidebar"] h1, section[data-testid="stSidebar"] h2,
section[data-testid="stSidebar"] h3, section[data-testid="stSidebar"] .stCaption,
section[data-testid="stSidebar"] [data-testid="stCaptionContainer"] {
    color: #e5e7eb !important;
}
section[data-testid="stSidebar"] .stRadio label { font-size: 0.95rem; }
section[data-testid="stSidebar"] hr { border-color: #374151; }

/* Slider: tick min/max labels and the floating value bubble above the thumb
   render as raw text directly on the dark background — these were previously
   invisible. Give them explicit light/branded styling. */
section[data-testid="stSidebar"] [data-testid="stTickBarMin"],
section[data-testid="stSidebar"] [data-testid="stTickBarMax"] {
    color: #cbd5e1 !important;
}
section[data-testid="stSidebar"] [data-testid="stThumbValue"] {
    color: #ffffff !important;
    background-color: #6366f1 !important;
    border-radius: 6px !important;
}
section[data-testid="stSidebar"] div[role="slider"] { background-color: #6366f1 !important; }

/* Multiselect / selectbox chips ("tags") need their own readable pill styling
   rather than inheriting page text color */
section[data-testid="stSidebar"] span[data-baseweb="tag"] {
    background-color: #4f46e5 !important;
    color: #ffffff !important;
}
section[data-testid="stSidebar"] span[data-baseweb="tag"] * { color: #ffffff !important; }

/* Tooltip "?" help icons are barely visible on dark backgrounds by default */
section[data-testid="stSidebar"] [data-testid="stTooltipIcon"] { color: #9ca3af !important; }

/* ...but inputs/dropdowns keep their own light background, so they need dark text
   (this is the fix for the washed-out Log Out button / unreadable dropdown text) */
section[data-testid="stSidebar"] div[data-baseweb="select"] * ,
section[data-testid="stSidebar"] input,
section[data-testid="stSidebar"] div[data-baseweb="input"] {
    color: #111827 !important;
}
/* ...except the tag pills we just styled white-on-indigo above — restore that */
section[data-testid="stSidebar"] div[data-baseweb="select"] span[data-baseweb="tag"] * {
    color: #ffffff !important;
}

/* Log Out button: give it its own solid, clearly-readable styling */
section[data-testid="stSidebar"] .stButton > button {
    background: linear-gradient(135deg, #ef4444, #dc2626) !important;
    border: none !important;
    border-radius: 10px !important;
    font-weight: 600 !important;
}
section[data-testid="stSidebar"] .stButton > button * {
    color: #ffffff !important;
}
section[data-testid="stSidebar"] .stButton > button:hover {
    background: linear-gradient(135deg, #dc2626, #b91c1c) !important;
}

div[data-testid="stMetric"] {
    background-color: #ffffff; border: 1px solid #e2e8f0;
    padding: 1rem 1.1rem; border-radius: 14px;
    box-shadow: 0 1px 3px rgba(0,0,0,0.04);
}
div[data-testid="stMetricLabel"] { color: #64748b; font-weight: 500; }

h1, h2, h3 { font-weight: 700 !important; color: #111827; }

.header-banner {
    background: linear-gradient(135deg, var(--brand-1), var(--brand-2));
    border-radius: 16px; padding: 1.4rem 1.8rem; color: white;
    margin-bottom: 1.4rem;
}
.header-banner h1 { color: white !important; margin: 0; font-size: 1.7rem; }
.header-banner p { margin: 0.25rem 0 0 0; opacity: 0.92; }

.risk-high { color: #dc2626; font-weight: 700; }
.risk-medium { color: #d97706; font-weight: 700; }
.risk-low { color: #16a34a; font-weight: 700; }

.card {
    background: #ffffff; border: 1px solid #e2e8f0; border-radius: 14px;
    padding: 1.1rem 1.3rem; box-shadow: 0 1px 3px rgba(0,0,0,0.04);
}

.user-badge {
    background: rgba(255,255,255,0.08); border-radius: 12px;
    padding: 0.7rem 0.9rem; margin-bottom: 0.6rem;
}

div[data-testid="stExpander"] {
    border-radius: 12px !important; border: 1px solid #e2e8f0 !important;
}

/* Interactivity polish: smooth hover states across the app */
.stButton > button, .stDownloadButton > button {
    transition: transform 0.12s ease, box-shadow 0.12s ease !important;
}
.stButton > button:hover, .stDownloadButton > button:hover {
    transform: translateY(-1px);
    box-shadow: 0 4px 12px rgba(0,0,0,0.12) !important;
}
div[data-testid="stMetric"] { transition: box-shadow 0.15s ease; }
div[data-testid="stMetric"]:hover { box-shadow: 0 4px 14px rgba(0,0,0,0.08); }

/* Sidebar nav — highlight the active-feeling radio row on hover */
section[data-testid="stSidebar"] .stRadio > div[role="radiogroup"] > label {
    border-radius: 10px; padding: 0.35rem 0.5rem; transition: background-color 0.12s ease;
}
section[data-testid="stSidebar"] .stRadio > div[role="radiogroup"] > label:hover {
    background-color: rgba(255,255,255,0.08);
}

.badge-pill {
    display: inline-block; padding: 0.2rem 0.7rem; border-radius: 999px;
    font-size: 0.78rem; font-weight: 700; letter-spacing: 0.02em;
}
.pulse-dot {
    display: inline-block; width: 8px; height: 8px; border-radius: 50%;
    background: #ef4444; margin-right: 6px;
    animation: pulse 1.6s infinite;
}
@keyframes pulse {
    0% { box-shadow: 0 0 0 0 rgba(239,68,68,0.55); }
    70% { box-shadow: 0 0 0 8px rgba(239,68,68,0); }
    100% { box-shadow: 0 0 0 0 rgba(239,68,68,0); }
}
</style>
""", unsafe_allow_html=True)

# ---------------------------------------------------------------------------
# Auth gate — nothing below this runs until the person is logged in
# ---------------------------------------------------------------------------
if not auth.is_authenticated():
    render_auth_page()
    st.stop()

user = auth.current_user()


# ---------------------------------------------------------------------------
# Data loading (cached)
# ---------------------------------------------------------------------------
@st.cache_data
def load_predictions():
    path = PROCESSED_DIR / "predictions_latest.csv"
    if not path.exists():
        return None
    return pd.read_csv(path)


@st.cache_data
def load_metrics():
    import json
    path = MODEL_DIR / "metrics.json"
    if not path.exists():
        return None
    with open(path) as f:
        return json.load(f)


@st.cache_data
def load_global_importance():
    path = PROCESSED_DIR / "global_feature_importance.csv"
    if not path.exists():
        return None
    return pd.read_csv(path)


@st.cache_resource
def load_model_artifacts():
    model = joblib.load(MODEL_DIR / "churn_model.pkl")
    feature_names = joblib.load(MODEL_DIR / "feature_names.pkl")
    explainer, _ = explainability.get_explainer(model)
    return model, feature_names, explainer


base_df = load_predictions()

if base_df is None:
    st.error("⚠️ No predictions found. Please run the pipeline first:")
    st.code("python train_pipeline.py", language="bash")
    st.stop()

metrics = load_metrics()
global_imp = load_global_importance()

# Pull in this user's own manually-added customers (persisted locally per account)
my_customers = user_data.get_manual_customers(user["username"])
if not my_customers.empty:
    my_customers = my_customers.copy()
    my_customers["SegmentLabel"] = my_customers.get("SegmentLabel", "Manually Added")
    my_customers["SegmentLabel"] = my_customers["SegmentLabel"].fillna("Manually Added")

# ---------------------------------------------------------------------------
# Sidebar
# ---------------------------------------------------------------------------
st.sidebar.markdown(f"""
<div class="user-badge">
    <div style="font-weight:700; font-size:1rem; color:#f9fafb;">👋 {user['name']}</div>
    <div style="font-size:0.8rem; color:#9ca3af;">{user['email']}</div>
</div>
""", unsafe_allow_html=True)

if st.sidebar.button("Log Out", use_container_width=True):
    auth.logout_session()
    st.toast("Logged out successfully.", icon="👋")
    st.rerun()

st.sidebar.divider()
st.sidebar.markdown("### 📡 ChurnIQ")
st.sidebar.caption("Customer Churn Prediction & Retention Intelligence")

_hr_count = int((base_df["risk_segment"] == "High Risk").sum())
st.sidebar.markdown(
    f'<div style="margin: 0.3rem 0 0.8rem 0;">'
    f'<span class="pulse-dot"></span>'
    f'<span style="font-size:0.85rem; color:#fca5a5; font-weight:600;">{_hr_count:,} customers currently high-risk</span>'
    f'</div>', unsafe_allow_html=True
)
st.sidebar.divider()

page = st.sidebar.radio(
    "Navigate",
    ["🏠 Executive Overview", "➕ Add Customer & Predict", "📤 Bulk Upload & Predict",
     "🎛️ What-If Simulator", "🔍 Customer Explorer", "🧩 Segmentation",
     "📈 Model Performance", "💌 Retention Actions", "📥 Reports"],
    label_visibility="collapsed",
)

st.sidebar.divider()
st.sidebar.subheader("Filters")
include_mine = st.sidebar.checkbox(
    "Include my added customers in charts", value=True,
    disabled=my_customers.empty,
    help="Blend the customers you've manually added into the Executive Overview, "
         "Segmentation, and Explorer views."
)

full_df = base_df.copy()
if include_mine and not my_customers.empty:
    common_cols = [c for c in base_df.columns if c in my_customers.columns]
    full_df = pd.concat([base_df, my_customers[common_cols]], ignore_index=True)

risk_filter = st.sidebar.multiselect(
    "Risk Segment", options=full_df["risk_segment"].dropna().unique().tolist(),
    default=full_df["risk_segment"].dropna().unique().tolist()
)
contract_filter = st.sidebar.multiselect(
    "Contract Type", options=full_df["Contract"].dropna().unique().tolist(),
    default=full_df["Contract"].dropna().unique().tolist()
)
tenure_range = st.sidebar.slider(
    "Tenure (months)", int(full_df["tenure"].min()), int(full_df["tenure"].max()),
    (int(full_df["tenure"].min()), int(full_df["tenure"].max()))
)

mask = (
    full_df["risk_segment"].isin(risk_filter)
    & full_df["Contract"].isin(contract_filter)
    & full_df["tenure"].between(*tenure_range)
)
fdf = full_df[mask].copy()

st.sidebar.divider()
st.sidebar.caption(f"Showing {len(fdf):,} of {len(full_df):,} customers")
if "PredictionDate" in base_df.columns:
    st.sidebar.caption(f"Model last scored: {base_df['PredictionDate'].iloc[0]}")


def header(title: str, subtitle: str):
    st.markdown(f"""
    <div class="header-banner">
        <h1>{title}</h1>
        <p>{subtitle}</p>
    </div>
    """, unsafe_allow_html=True)


RISK_COLORS = {"Low Risk": "#16a34a", "Medium Risk": "#d97706", "High Risk": "#dc2626"}


def churn_gauge(probability: float, title: str = "Churn Probability", height: int = 260):
    """An interactive-feeling gauge chart for a single customer's churn risk."""
    color = "#16a34a" if probability < 0.3 else ("#d97706" if probability < 0.6 else "#dc2626")
    fig = go.Figure(go.Indicator(
        mode="gauge+number",
        value=probability * 100,
        number={"suffix": "%", "font": {"size": 34}},
        title={"text": title, "font": {"size": 14, "color": "#64748b"}},
        gauge={
            "axis": {"range": [0, 100], "tickwidth": 1, "tickcolor": "#cbd5e1"},
            "bar": {"color": color, "thickness": 0.28},
            "bgcolor": "white",
            "borderwidth": 0,
            "steps": [
                {"range": [0, 30], "color": "#dcfce7"},
                {"range": [30, 60], "color": "#fef3c7"},
                {"range": [60, 100], "color": "#fee2e2"},
            ],
        },
    ))
    fig.update_layout(height=height, margin=dict(l=20, r=20, t=45, b=10))
    return fig


# ---------------------------------------------------------------------------
# Custom top bar — replaces the native Streamlit toolbar we hid (Deploy/Rerun/
# Clear cache/Record screen). Gives back a "refresh" action and an at-a-glance
# freshness indicator without exposing raw dev tools to end users.
# ---------------------------------------------------------------------------
if "last_refreshed" not in st.session_state:
    st.session_state["last_refreshed"] = datetime.now()

tb1, tb2, tb3 = st.columns([5, 2, 1.4])
with tb1:
    st.markdown(
        f'<div style="padding-top:0.4rem; color:#64748b; font-size:0.85rem;">📍 {page}</div>',
        unsafe_allow_html=True
    )
with tb2:
    st.markdown(
        f'<div style="padding-top:0.4rem; color:#94a3b8; font-size:0.8rem; text-align:right;">'
        f'🕒 Updated {st.session_state["last_refreshed"].strftime("%I:%M %p")}</div>',
        unsafe_allow_html=True
    )
with tb3:
    if st.button("🔄 Refresh", use_container_width=True, help="Reload the latest data and clear cached results"):
        load_predictions.clear()
        load_metrics.clear()
        load_global_importance.clear()
        load_model_artifacts.clear()
        st.session_state["last_refreshed"] = datetime.now()
        st.toast("Refreshed.", icon="🔄")
        st.rerun()

# ---------------------------------------------------------------------------
# PAGE: Executive Overview
# ---------------------------------------------------------------------------
if page == "🏠 Executive Overview":
    header("Executive Overview", "Real-time churn risk & business impact summary")

    c1, c2, c3, c4, c5 = st.columns(5)
    c1.metric("Total Customers", f"{len(fdf):,}")
    c2.metric("Predicted Churn Rate", f"{fdf['predicted_churn'].mean():.1%}")
    c3.metric("High-Risk Customers", f"{(fdf['risk_segment'] == 'High Risk').sum():,}")
    clv_at_risk = fdf.loc[fdf["risk_segment"] != "Low Risk", "CLV_Estimate"].sum()
    c4.metric("CLV at Risk", f"${clv_at_risk:,.0f}")
    if metrics:
        c5.metric("Model ROC-AUC", f"{metrics['roc_auc']:.3f}")

    st.divider()
    col1, col2 = st.columns([1.2, 1])

    with col1:
        st.subheader("Risk Distribution")
        risk_counts = fdf["risk_segment"].value_counts().reindex(["Low Risk", "Medium Risk", "High Risk"]).fillna(0)
        fig = px.bar(
            x=risk_counts.index, y=risk_counts.values, color=risk_counts.index,
            color_discrete_map=RISK_COLORS,
            labels={"x": "Risk Segment", "y": "Customers"}, text=risk_counts.values
        )
        fig.update_layout(showlegend=False, height=380, plot_bgcolor="white")
        st.plotly_chart(fig, use_container_width=True)

    with col2:
        st.subheader("Churn by Contract Type")
        contract_churn = fdf.groupby("Contract")["predicted_churn"].mean().sort_values(ascending=False)
        fig2 = px.pie(values=contract_churn.values, names=contract_churn.index, hole=0.5,
                      color_discrete_sequence=px.colors.sequential.Sunsetdark)
        fig2.update_layout(height=380)
        st.plotly_chart(fig2, use_container_width=True)

    col3, col4 = st.columns(2)
    with col3:
        st.subheader("Churn Probability Distribution")
        fig3 = px.histogram(fdf, x="churn_probability", nbins=30, color="risk_segment",
                             color_discrete_map=RISK_COLORS)
        fig3.update_layout(height=350, plot_bgcolor="white")
        st.plotly_chart(fig3, use_container_width=True)

    with col4:
        st.subheader("CLV at Risk by Segment")
        clv_by_seg = fdf.groupby("risk_segment")["CLV_Estimate"].sum().reindex(["Low Risk", "Medium Risk", "High Risk"]).fillna(0)
        fig4 = px.bar(x=clv_by_seg.index, y=clv_by_seg.values, color=clv_by_seg.index,
                      color_discrete_map=RISK_COLORS, labels={"x": "", "y": "CLV ($)"})
        fig4.update_layout(showlegend=False, height=350, plot_bgcolor="white")
        st.plotly_chart(fig4, use_container_width=True)

    if global_imp is not None:
        st.divider()
        st.subheader("🔑 Top Churn Drivers (Global SHAP Importance)")
        fig5 = px.bar(global_imp.sort_values("importance"), x="importance", y="feature", orientation="h",
                      color="importance", color_continuous_scale="Reds")
        fig5.update_layout(height=450, coloraxis_showscale=False, plot_bgcolor="white")
        st.plotly_chart(fig5, use_container_width=True)

    if not my_customers.empty:
        st.divider()
        st.subheader("🙋 Your Added Customers — Quick Insights")
        mc1, mc2, mc3 = st.columns(3)
        mc1.metric("You've Added", len(my_customers))
        mc2.metric("Avg. Churn Risk", f"{my_customers['churn_probability'].mean():.1%}")
        mc3.metric("Total CLV Estimated", f"${my_customers['CLV_Estimate'].sum():,.0f}")

# ---------------------------------------------------------------------------
# PAGE: Add Customer & Predict
# ---------------------------------------------------------------------------
elif page == "➕ Add Customer & Predict":
    header("Add a Customer & Predict", "Enter a customer's details to get an instant churn prediction, "
                                        "explanation, and retention recommendation")

    with st.form("add_customer_form"):
        st.markdown("#### Demographics")
        d1, d2, d3, d4 = st.columns(4)
        gender = d1.selectbox("Gender", ["Female", "Male"])
        senior = d2.selectbox("Senior Citizen", ["No", "Yes"])
        partner = d3.selectbox("Has Partner", ["Yes", "No"])
        dependents = d4.selectbox("Has Dependents", ["Yes", "No"])

        st.markdown("#### Account")
        a1, a2, a3 = st.columns(3)
        tenure = a1.number_input("Tenure (months)", min_value=0, max_value=100, value=12)
        contract = a2.selectbox("Contract", ["Month-to-month", "One year", "Two year"])
        paperless = a3.selectbox("Paperless Billing", ["Yes", "No"])
        payment = st.selectbox(
            "Payment Method",
            ["Electronic check", "Mailed check", "Bank transfer (automatic)", "Credit card (automatic)"]
        )

        st.markdown("#### Services")
        s1, s2, s3 = st.columns(3)
        phone = s1.selectbox("Phone Service", ["Yes", "No"])
        multiple_lines = s2.selectbox("Multiple Lines", ["No", "Yes", "No phone service"])
        internet = s3.selectbox("Internet Service", ["Fiber optic", "DSL", "No"])

        s4, s5, s6 = st.columns(3)
        online_security = s4.selectbox("Online Security", ["No", "Yes", "No internet service"])
        online_backup = s5.selectbox("Online Backup", ["No", "Yes", "No internet service"])
        device_protection = s6.selectbox("Device Protection", ["No", "Yes", "No internet service"])

        s7, s8 = st.columns(2)
        tech_support = s7.selectbox("Tech Support", ["No", "Yes", "No internet service"])
        streaming_tv = s8.selectbox("Streaming TV", ["No", "Yes", "No internet service"])
        streaming_movies = st.selectbox("Streaming Movies", ["No", "Yes", "No internet service"])

        st.markdown("#### Charges")
        c1, c2 = st.columns(2)
        monthly_charges = c1.number_input("Monthly Charges ($)", min_value=0.0, max_value=500.0, value=70.0, step=0.5)
        total_charges = c2.number_input("Total Charges to Date ($)", min_value=0.0, max_value=20000.0,
                                          value=float(monthly_charges * max(tenure, 1)), step=1.0)

        submitted = st.form_submit_button("🔮 Predict Churn Risk", use_container_width=True, type="primary")

    if submitted:
        raw_input = {
            "gender": gender, "SeniorCitizen": 1 if senior == "Yes" else 0,
            "Partner": partner, "Dependents": dependents, "tenure": tenure,
            "PhoneService": phone, "MultipleLines": multiple_lines, "InternetService": internet,
            "OnlineSecurity": online_security, "OnlineBackup": online_backup,
            "DeviceProtection": device_protection, "TechSupport": tech_support,
            "StreamingTV": streaming_tv, "StreamingMovies": streaming_movies,
            "Contract": contract, "PaperlessBilling": paperless, "PaymentMethod": payment,
            "MonthlyCharges": monthly_charges, "TotalCharges": total_charges,
        }

        with st.spinner("Scoring customer and computing explanation..."):
            result = predict_single_customer(raw_input)

        st.divider()
        st.subheader(f"Result for {result['customerID']}")

        g1, g2 = st.columns([1, 1.4])
        with g1:
            st.plotly_chart(churn_gauge(result["churn_probability"]), use_container_width=True)
        with g2:
            st.markdown("<br>", unsafe_allow_html=True)
            badge_color = RISK_COLORS.get(result["risk_segment"], "#64748b")
            st.markdown(
                f'<span class="badge-pill" style="background:{badge_color}22; color:{badge_color};">'
                f'{result["risk_segment"]}</span>', unsafe_allow_html=True
            )
            st.metric("Estimated Customer Lifetime Value", f"${result['CLV_Estimate']:,.0f}")
            st.metric("Expected Remaining Months", f"{result.get('ExpectedRemainingMonths', 0):.0f} mo")

        shap_rows = pd.DataFrame(result["_shap_contributions"])
        fig = px.bar(
            shap_rows.sort_values("shap_value"), x="shap_value", y="feature", orientation="h",
            color="shap_value", color_continuous_scale="RdYlGn_r",
            title="Why this prediction?", labels={"shap_value": "Impact on churn risk", "feature": ""}
        )
        fig.update_layout(coloraxis_showscale=False, height=350, plot_bgcolor="white")
        st.plotly_chart(fig, use_container_width=True)

        st.markdown("**Plain-language explanation:**")
        for e in result["TopRiskFactors"].split(";"):
            st.markdown(f"- {e.strip()}")

        st.markdown("**Recommended retention action:**")
        st.info(result["Recommendation"])

        # Persist to this user's personal local store (drop non-CSV-friendly field)
        storable = {k: v for k, v in result.items() if k != "_shap_contributions"}
        user_data.add_manual_customer(user["username"], storable)
        st.toast(f"Saved {result['customerID']} to your account.", icon="✅")
        st.success("✅ Saved to your account. This customer now appears in your charts and reports "
                   "(toggle it in the sidebar filter).")
        load_predictions.clear()

    if not my_customers.empty:
        st.divider()
        st.subheader("Your Previously Added Customers")
        st.dataframe(
            my_customers[["customerID", "Contract", "tenure", "MonthlyCharges",
                           "churn_probability", "risk_segment", "CLV_Estimate"]]
            .sort_values("PredictionDate", ascending=False)
            .style.format({"churn_probability": "{:.1%}", "MonthlyCharges": "${:.2f}", "CLV_Estimate": "${:,.0f}"}),
            use_container_width=True
        )
        if st.button("🗑️ Clear all my added customers"):
            user_data.clear_manual_customers(user["username"])
            st.toast("Cleared your added customers.", icon="🗑️")
            st.rerun()

# ---------------------------------------------------------------------------
# PAGE: Bulk Upload & Predict
# ---------------------------------------------------------------------------
elif page == "📤 Bulk Upload & Predict":
    header("Bulk Upload & Predict", "Upload a CSV of many customers at once and get instant "
                                     "predictions, charts, and a downloadable report for all of them")

    with st.expander("📄 What should my CSV look like?"):
        st.markdown(
            "Your file needs these columns: `gender`, `SeniorCitizen`, `Partner`, `Dependents`, "
            "`tenure`, `PhoneService`, `MultipleLines`, `InternetService`, `OnlineSecurity`, "
            "`OnlineBackup`, `DeviceProtection`, `TechSupport`, `StreamingTV`, `StreamingMovies`, "
            "`Contract`, `PaperlessBilling`, `PaymentMethod`, `MonthlyCharges`, `TotalCharges`. "
            "A `customerID` column is optional — one will be generated for any row that's missing it."
        )
        st.download_button(
            "⬇️ Download a starter template CSV", batch_predict.template_csv_bytes(),
            "churniq_upload_template.csv", "text/csv"
        )

    uploaded = st.file_uploader("Upload your customer CSV", type=["csv"])

    if uploaded is not None:
        try:
            upload_df = pd.read_csv(uploaded)
        except Exception as e:
            st.error(f"Couldn't read that file as a CSV: {e}")
            upload_df = None

        if upload_df is not None:
            missing = batch_predict.validate_columns(upload_df)
            if missing:
                st.error(f"Missing required column(s): {', '.join(missing)}. "
                         f"Check the template above for the exact format.")
            else:
                with st.spinner(f"Scoring {len(upload_df):,} customers..."):
                    try:
                        scored = batch_predict.score_batch(upload_df)
                    except batch_predict.BatchValidationError as e:
                        st.error(str(e))
                        scored = None

                if scored is not None:
                    st.toast(f"Scored {len(scored):,} customers.", icon="📊")
                    st.success(f"✅ Scored {len(scored):,} customers.")

                    b1, b2, b3, b4 = st.columns(4)
                    b1.metric("Customers Uploaded", f"{len(scored):,}")
                    b2.metric("Predicted Churn Rate", f"{scored['predicted_churn'].mean():.1%}")
                    b3.metric("High-Risk Count", f"{(scored['risk_segment'] == 'High Risk').sum():,}")
                    b4.metric("Total CLV at Risk",
                              f"${scored.loc[scored['risk_segment'] != 'Low Risk', 'CLV_Estimate'].sum():,.0f}")

                    st.divider()
                    bc1, bc2 = st.columns(2)
                    with bc1:
                        st.subheader("Risk Distribution")
                        rc = scored["risk_segment"].value_counts().reindex(
                            ["Low Risk", "Medium Risk", "High Risk"]).fillna(0)
                        fig = px.bar(x=rc.index, y=rc.values, color=rc.index,
                                    color_discrete_map=RISK_COLORS, labels={"x": "", "y": "Customers"})
                        fig.update_layout(showlegend=False, height=340, plot_bgcolor="white")
                        st.plotly_chart(fig, use_container_width=True)
                    with bc2:
                        st.subheader("Churn Probability Spread")
                        fig2 = px.histogram(scored, x="churn_probability", nbins=20, color="risk_segment",
                                            color_discrete_map=RISK_COLORS)
                        fig2.update_layout(height=340, plot_bgcolor="white")
                        st.plotly_chart(fig2, use_container_width=True)

                    st.divider()
                    st.subheader("Scored Results")
                    st.dataframe(
                        scored[["customerID", "Contract", "tenure", "MonthlyCharges",
                                "churn_probability", "risk_segment", "CLV_Estimate", "Recommendation"]]
                        .sort_values("churn_probability", ascending=False)
                        .style.format({"churn_probability": "{:.1%}", "MonthlyCharges": "${:.2f}",
                                       "CLV_Estimate": "${:,.0f}"}),
                        use_container_width=True, height=380
                    )

                    dl1, dl2 = st.columns(2)
                    with dl1:
                        st.download_button(
                            "⬇️ Download Scored CSV", scored.to_csv(index=False).encode("utf-8"),
                            "churniq_bulk_scored.csv", "text/csv", use_container_width=True
                        )
                    with dl2:
                        if st.button("💾 Save all to my account", use_container_width=True, type="primary"):
                            storable = scored.drop(columns=["Churn", "ChurnFlag"], errors="ignore")
                            for _, r in storable.iterrows():
                                user_data.add_manual_customer(user["username"], r.to_dict())
                            st.toast(f"Saved {len(storable):,} customers to your account.", icon="💾")
                            st.success("Saved! These customers now appear across your dashboard.")
                            load_predictions.clear()

# ---------------------------------------------------------------------------
# PAGE: What-If Simulator (live, interactive)
# ---------------------------------------------------------------------------
elif page == "🎛️ What-If Simulator":
    header("What-If Simulator", "Drag the controls and watch the churn risk update instantly — "
                                 "a hands-on way to see what actually moves the needle")

    start_mode = st.radio(
        "Start from", ["A blank scenario", "An existing customer"], horizontal=True,
        label_visibility="collapsed"
    )

    base_values = {
        "gender": "Female", "SeniorCitizen": "No", "Partner": "Yes", "Dependents": "No",
        "tenure": 12, "PhoneService": "Yes", "MultipleLines": "No", "InternetService": "Fiber optic",
        "OnlineSecurity": "No", "OnlineBackup": "No", "DeviceProtection": "No", "TechSupport": "No",
        "StreamingTV": "No", "StreamingMovies": "No", "Contract": "Month-to-month",
        "PaperlessBilling": "Yes", "PaymentMethod": "Electronic check",
        "MonthlyCharges": 70.0, "TotalCharges": 840.0,
    }
    baseline_probability = None

    if start_mode == "An existing customer":
        pick_id = st.selectbox("Pick a customer to start from", options=fdf["customerID"].tolist())
        if pick_id:
            prow = full_df[full_df["customerID"] == pick_id].iloc[0]
            for k in base_values:
                if k in prow and pd.notna(prow[k]):
                    base_values[k] = prow[k]
            base_values["SeniorCitizen"] = "Yes" if int(prow.get("SeniorCitizen", 0)) == 1 else "No"
            baseline_probability = float(prow["churn_probability"])

    st.divider()

    @st.fragment
    def render_whatif_controls(base_values: dict, baseline_probability):
        """Wrapped in st.fragment so dragging a slider only re-runs THIS block —
        not the entire app (data loads, sidebar, other widgets). This is the
        actual fix for What-If Simulator feeling sluggish: without it, every
        slider tick reruns the whole ~1000-line script from top to bottom."""
        sim1, sim2 = st.columns([1, 1])

        with sim1:
            st.markdown("##### 🎚️ Adjust the scenario")
            contract = st.selectbox("Contract", ["Month-to-month", "One year", "Two year"],
                                     index=["Month-to-month", "One year", "Two year"].index(base_values["Contract"]))
            tenure = st.slider("Tenure (months)", 0, 72, int(base_values["tenure"]))
            internet = st.selectbox("Internet Service", ["Fiber optic", "DSL", "No"],
                                     index=["Fiber optic", "DSL", "No"].index(base_values["InternetService"]))
            tech_support = st.selectbox("Tech Support", ["No", "Yes", "No internet service"],
                                         index=["No", "Yes", "No internet service"].index(
                                             base_values["TechSupport"]) if base_values["TechSupport"] in
                                         ["No", "Yes", "No internet service"] else 0)
            payment = st.selectbox(
                "Payment Method",
                ["Electronic check", "Mailed check", "Bank transfer (automatic)", "Credit card (automatic)"],
                index=["Electronic check", "Mailed check", "Bank transfer (automatic)",
                       "Credit card (automatic)"].index(base_values["PaymentMethod"])
                if base_values["PaymentMethod"] in ["Electronic check", "Mailed check",
                                                      "Bank transfer (automatic)", "Credit card (automatic)"] else 0
            )
            monthly_charges = st.slider("Monthly Charges ($)", 18.0, 120.0, float(base_values["MonthlyCharges"]))
            paperless = st.selectbox("Paperless Billing", ["Yes", "No"],
                                      index=["Yes", "No"].index(base_values["PaperlessBilling"])
                                      if base_values["PaperlessBilling"] in ["Yes", "No"] else 0)

        raw_input = dict(base_values)
        raw_input.update({
            "Contract": contract, "tenure": tenure, "InternetService": internet,
            "TechSupport": tech_support, "PaymentMethod": payment,
            "MonthlyCharges": monthly_charges, "TotalCharges": monthly_charges * max(tenure, 1),
            "PaperlessBilling": paperless,
            "SeniorCitizen": 1 if base_values["SeniorCitizen"] == "Yes" else 0,
        })

        # Fast path — no SHAP — so this updates instantly on every slider drag
        live_result = predict_single_customer(raw_input, customer_id="SIM-PREVIEW", with_shap=False)

        with sim2:
            st.markdown("##### 📊 Live result")
            st.plotly_chart(churn_gauge(live_result["churn_probability"], "Simulated Churn Probability"),
                            use_container_width=True)

            badge_color = RISK_COLORS.get(live_result["risk_segment"], "#64748b")
            st.markdown(
                f'<div style="text-align:center;">'
                f'<span class="badge-pill" style="background:{badge_color}22; color:{badge_color};">'
                f'{live_result["risk_segment"]}</span></div>', unsafe_allow_html=True
            )

            if baseline_probability is not None:
                delta = live_result["churn_probability"] - baseline_probability
                st.metric("vs. Original Customer", f"{live_result['churn_probability']:.1%}",
                          delta=f"{delta:+.1%}", delta_color="inverse")

            st.metric("Estimated CLV Under This Scenario", f"${live_result['CLV_Estimate']:,.0f}")

            if st.button("🧠 Explain this scenario (SHAP)", use_container_width=True):
                with st.spinner("Computing explanation..."):
                    explained = predict_single_customer(raw_input, customer_id="SIM-PREVIEW", with_shap=True)
                for e in explained["TopRiskFactors"].split(";"):
                    st.markdown(f"- {e.strip()}")
                st.info(explained["Recommendation"])

    render_whatif_controls(base_values, baseline_probability)

    st.caption("💡 Tip: this simulator doesn't save anything — it's a sandbox for testing "
               "\"what would happen if...\" scenarios in real time. ⚡ Powered by `st.fragment` — "
               "only this panel re-runs when you move a slider, not the whole app.")

# ---------------------------------------------------------------------------
elif page == "🔍 Customer Explorer":
    header("Find a Customer", "Look up any customer to see, in plain terms, whether "
                                "they're likely to leave — and why.")

    st.markdown("##### Step 1 · Find the customer")
    search = st.text_input("🔎 Type a Customer ID (or part of one) to search",
                            placeholder="e.g. 7590 or MAN-")
    show_df = fdf.copy()
    if search:
        show_df = show_df[show_df["customerID"].str.contains(search, case=False, na=False)]
    show_df = show_df.sort_values("churn_probability", ascending=False)

    if show_df.empty:
        st.warning("No customers match that search. Try a different ID or clear the sidebar filters.")
        st.stop()

    risk_labels = show_df.set_index("customerID")["risk_segment"].to_dict()
    risk_icons = {"Low Risk": "🟢", "Medium Risk": "🟡", "High Risk": "🔴"}
    selected_id = st.selectbox(
        "Pick a customer",
        options=show_df["customerID"].tolist(),
        format_func=lambda cid: f"{risk_icons.get(risk_labels.get(cid), '⚪')}  {cid}  —  {risk_labels.get(cid, '')}"
    )

    with st.expander(f"📋 Browse all {len(show_df):,} matching customers in a table"):
        display_cols = ["customerID", "Contract", "tenure", "MonthlyCharges",
                         "churn_probability", "risk_segment", "CLV_Estimate"]
        st.dataframe(
            show_df[display_cols].style.format({
                "churn_probability": "{:.1%}", "MonthlyCharges": "${:.2f}", "CLV_Estimate": "${:,.0f}"
            }),
            use_container_width=True, height=300
        )

    if not selected_id:
        st.stop()

    crow = full_df[full_df["customerID"] == selected_id].iloc[0]

    st.divider()
    st.markdown("##### Step 2 · Their risk, at a glance")

    risk = crow["risk_segment"]
    risk_color = RISK_COLORS.get(risk, "#64748b")
    risk_message = {
        "Low Risk": "This customer looks stable — no action needed right now.",
        "Medium Risk": "A few warning signs are showing up. Worth keeping an eye on.",
        "High Risk": "This customer is very likely to leave soon. Consider reaching out.",
    }.get(risk, "")

    gcol, tcol = st.columns([1, 1.4])
    with gcol:
        st.plotly_chart(churn_gauge(crow["churn_probability"]), use_container_width=True)
    with tcol:
        st.markdown(f"""
        <div class="card" style="text-align:center; padding:1.6rem; border-left: 6px solid {risk_color}; height: 100%;">
            <div style="font-size:2rem;">{risk_icons.get(risk, '⚪')}</div>
            <div style="font-size:1.5rem; font-weight:800; color:{risk_color}; margin-top:0.2rem;">
                {crow['churn_probability']:.0%} chance of leaving — {risk}
            </div>
            <div style="color:#64748b; margin-top:0.4rem;">{risk_message}</div>
        </div>
        """, unsafe_allow_html=True)

    st.markdown("<br>", unsafe_allow_html=True)
    p1, p2, p3, p4 = st.columns(4)
    p1.metric("📄 Contract", crow["Contract"])
    p2.metric("📅 Tenure", f"{int(crow['tenure'])} mo")
    p3.metric("💳 Monthly Bill", f"${crow['MonthlyCharges']:.2f}")
    p4.metric("💰 Est. Lifetime Value", f"${crow['CLV_Estimate']:,.0f}")

    st.divider()
    st.markdown("##### Step 3 · Why we think this")

    is_manual = str(selected_id).startswith("MAN-")
    with st.spinner("Working it out..."):
        try:
            if is_manual:
                row_dict = crow[REQUIRED_FIELDS].to_dict()
                result = predict_single_customer(row_dict, customer_id=selected_id)
                contributions = pd.DataFrame(result["_shap_contributions"])
            else:
                model, feature_names, explainer = load_model_artifacts()
                base_full = pd.read_csv(PROCESSED_DIR / "churn_segmented.csv")
                row_df = base_full[base_full["customerID"] == selected_id]
                X, _ = model_mod.prepare_xy(row_df.assign(ChurnFlag=0, Churn="No"))
                for c in feature_names:
                    if c not in X.columns:
                        X[c] = 0
                X = X[feature_names]
                contributions, _ = explainability.explain_customer(X, explainer, top_n=8)

            plain_points = []
            for _, r in contributions.sort_values("abs_impact", ascending=False).head(4).iterrows():
                arrow = "⬆️" if r["shap_value"] > 0 else "⬇️"
                verb = "is pushing risk **up**" if r["shap_value"] > 0 else "is pulling risk **down**"
                plain_points.append(f"{arrow} **{explainability._friendly_name(r['feature'])}** {verb}")

            for point in plain_points:
                st.markdown(f"- {point}")

            st.markdown("##### What should we do?")
            st.success(f"💡 {crow.get('Recommendation', 'No recommendation available.')}")

            with st.expander("🔬 See the full technical breakdown (SHAP chart & exact impact scores)"):
                fig = px.bar(
                    contributions.sort_values("shap_value"), x="shap_value", y="feature", orientation="h",
                    color="shap_value", color_continuous_scale="RdYlGn_r",
                    labels={"shap_value": "Impact on churn risk", "feature": ""}
                )
                fig.update_layout(coloraxis_showscale=False, height=380, plot_bgcolor="white")
                st.plotly_chart(fig, use_container_width=True)
                st.dataframe(contributions[["feature", "value", "shap_value"]], use_container_width=True)

        except Exception as e:
            st.warning(f"Could not compute a live explanation: {e}")
            if isinstance(crow.get("TopRiskFactors"), str) and crow["TopRiskFactors"]:
                st.markdown("**Top risk factors (precomputed):**")
                for f in crow["TopRiskFactors"].split(";"):
                    st.markdown(f"- {f.strip()}")

# ---------------------------------------------------------------------------
# PAGE: Segmentation
# ---------------------------------------------------------------------------
elif page == "🧩 Segmentation":
    header("Customer Segmentation", "Unsupervised KMeans clusters mapped to business personas")

    seg_summary = fdf.groupby("SegmentLabel").agg(
        customers=("customerID", "count"),
        avg_tenure=("tenure", "mean"),
        avg_monthly_charges=("MonthlyCharges", "mean"),
        churn_rate=("predicted_churn", "mean"),
        total_clv=("CLV_Estimate", "sum"),
    ).round(2).sort_values("churn_rate", ascending=False)
    st.dataframe(seg_summary.style.format({
        "avg_monthly_charges": "${:.2f}", "churn_rate": "{:.1%}", "total_clv": "${:,.0f}"
    }), use_container_width=True)

    col1, col2 = st.columns(2)
    with col1:
        fig = px.scatter(fdf, x="tenure", y="MonthlyCharges", color="SegmentLabel",
                          size="CLV_Estimate", hover_data=["customerID", "churn_probability"],
                          opacity=0.7)
        fig.update_layout(height=450, title="Segments by Tenure & Monthly Charges", plot_bgcolor="white")
        st.plotly_chart(fig, use_container_width=True)
    with col2:
        seg_counts = fdf["SegmentLabel"].value_counts()
        fig2 = px.pie(values=seg_counts.values, names=seg_counts.index, hole=0.4,
                      title="Segment Distribution")
        fig2.update_layout(height=450)
        st.plotly_chart(fig2, use_container_width=True)

# ---------------------------------------------------------------------------
# PAGE: Model Performance
# ---------------------------------------------------------------------------
elif page == "📈 Model Performance":
    header("Model Performance", "How reliable is the underlying churn model?")
    if metrics:
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Model", metrics["model_name"])
        c2.metric("ROC-AUC", f"{metrics['roc_auc']:.3f}")
        c3.metric("F1 Score", f"{metrics['f1_score']:.3f}")
        c4.metric("Test Set Size", metrics["n_test"])

        st.divider()
        col1, col2 = st.columns(2)
        with col1:
            st.subheader("Confusion Matrix")
            cm = np.array(metrics["confusion_matrix"])
            fig = px.imshow(cm, text_auto=True, color_continuous_scale="Blues",
                            labels=dict(x="Predicted", y="Actual"),
                            x=["No Churn", "Churn"], y=["No Churn", "Churn"])
            fig.update_layout(height=400)
            st.plotly_chart(fig, use_container_width=True)

        with col2:
            st.subheader("Classification Report")
            report_df = pd.DataFrame(metrics["classification_report"]).T
            st.dataframe(report_df.round(3), use_container_width=True, height=300)

        if global_imp is not None:
            st.divider()
            st.subheader("Global Feature Importance (SHAP)")
            fig = px.bar(global_imp.sort_values("importance"), x="importance", y="feature",
                        orientation="h", color="importance", color_continuous_scale="Viridis")
            fig.update_layout(height=500, coloraxis_showscale=False, plot_bgcolor="white")
            st.plotly_chart(fig, use_container_width=True)
    else:
        st.warning("No metrics found. Run `python train_pipeline.py` first.")

# ---------------------------------------------------------------------------
# PAGE: Retention Actions
# ---------------------------------------------------------------------------
elif page == "💌 Retention Actions":
    header("Retention Action Center", "Prioritized list of customers needing retention outreach")

    action_df = fdf[fdf["risk_segment"] != "Low Risk"].sort_values(
        ["risk_segment", "CLV_Estimate"], ascending=[True, False]
    )
    st.metric("Customers Needing Action", len(action_df))

    for _, row in action_df.head(25).iterrows():
        with st.expander(
            f"{'🔴' if row['risk_segment']=='High Risk' else '🟠'} {row['customerID']} — "
            f"{row['churn_probability']:.0%} risk — CLV ${row['CLV_Estimate']:,.0f}"
        ):
            c1, c2, c3 = st.columns(3)
            c1.write(f"**Contract:** {row['Contract']}")
            c2.write(f"**Tenure:** {row['tenure']} months")
            c3.write(f"**Monthly Charges:** ${row['MonthlyCharges']:.2f}")
            st.write(f"**Recommended Action:** {row.get('Recommendation', 'N/A')}")
            if isinstance(row.get("TopRiskFactors"), str) and row["TopRiskFactors"]:
                st.write(f"**Risk Factors:** {row['TopRiskFactors']}")

    st.info("💡 To automate this list as a weekly email alert, configure SMTP settings in `.env` "
            "and run `python scheduler.py` — see README for details.")

# ---------------------------------------------------------------------------
# PAGE: Reports / Downloads
# ---------------------------------------------------------------------------
elif page == "📥 Reports":
    header("Download Reports", "Export filtered data for offline analysis or sharing with stakeholders")

    st.subheader("Filtered Customer Report")
    csv_data = fdf.to_csv(index=False).encode("utf-8")
    st.download_button("⬇️ Download Filtered CSV", csv_data, "churniq_filtered_report.csv", "text/csv")

    st.subheader("High-Risk Customers Only")
    hr_data = fdf[fdf["risk_segment"] == "High Risk"].to_csv(index=False).encode("utf-8")
    st.download_button("⬇️ Download High-Risk CSV", hr_data, "churniq_high_risk_customers.csv", "text/csv")

    st.subheader("Executive Summary (Excel)")
    buffer = BytesIO()
    with pd.ExcelWriter(buffer, engine="openpyxl") as writer:
        fdf.to_excel(writer, sheet_name="All Customers", index=False)
        fdf[fdf["risk_segment"] == "High Risk"].to_excel(writer, sheet_name="High Risk", index=False)
        summary = fdf.groupby("risk_segment").agg(
            customers=("customerID", "count"), avg_clv=("CLV_Estimate", "mean"),
            total_clv=("CLV_Estimate", "sum")
        ).reset_index()
        summary.to_excel(writer, sheet_name="Summary", index=False)
    st.download_button("⬇️ Download Excel Workbook", buffer.getvalue(),
                       "churniq_report.xlsx",
                       "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet")

    st.divider()
    st.caption(f"Report generated: {datetime.now().strftime('%Y-%m-%d %H:%M')}")
