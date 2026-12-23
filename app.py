"""
app.py
------
BankGuard — Intelligent Banking Transaction Fraud & Risk Detection System.

A Streamlit application that lets an analyst explore transaction-level
fraud risk across a synthetic banking dataset: executive KPIs, an
interactive single-transaction risk checker, fraud analytics, a
per-customer explorer, and model-performance diagnostics.

Run:
    streamlit run app.py
"""

from __future__ import annotations

import os

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

import analytics
import risk_engine
from predictor import FraudPredictor

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_PATH = os.path.join(BASE_DIR, "data", "transactions.csv")

MERCHANT_CATEGORIES = [
    "grocery", "electronics", "travel", "dining", "utilities",
    "entertainment", "healthcare", "online_retail", "fuel", "jewelry",
    "cash_withdrawal", "money_transfer",
]
TRANSACTION_TYPES = [
    "purchase", "online_payment", "atm_withdrawal", "wire_transfer",
    "pos_payment", "bill_payment",
]
DEVICE_TYPES = ["mobile_app", "web_browser", "atm", "pos_terminal", "phone_banking"]
CITIES = [
    "New York", "Chicago", "Houston", "Phoenix", "Philadelphia",
    "San Antonio", "San Diego", "Dallas", "Austin", "Columbus",
    "Charlotte", "Seattle", "Denver", "Boston", "Atlanta",
]

RISK_COLORS = risk_engine.RISK_COLORS

st.set_page_config(
    page_title="BankGuard | Fraud & Risk Intelligence",
    page_icon="🛡️",
    layout="wide",
    initial_sidebar_state="expanded",
)


# --------------------------------------------------------------------------
# Styling
# --------------------------------------------------------------------------
def inject_css() -> None:
    st.markdown(
        """
        <style>
        .stApp { background-color: #0e1420; }
        #MainMenu, footer { visibility: hidden; }

        h1, h2, h3, h4 { font-family: 'Segoe UI', 'Helvetica Neue', sans-serif; }
        h1 { color: #f4f6fa; font-weight: 700; }
        h2, h3 { color: #e2e8f0; font-weight: 600; }
        p, li, span, label, div { color: #cbd5e1; }

        .bg-header {
            padding: 1.1rem 1.6rem;
            border-radius: 12px;
            background: linear-gradient(120deg, #10233f 0%, #0e3b2e 100%);
            border: 1px solid #1f2a44;
            margin-bottom: 1.4rem;
        }
        .bg-header h1 { margin: 0; font-size: 1.7rem; color: #f8fafc; }
        .bg-header p { margin: 0.2rem 0 0 0; color: #9fb3c8; font-size: 0.95rem; }

        .kpi-card {
            background: #131c2e;
            border: 1px solid #22304a;
            border-radius: 12px;
            padding: 1rem 1.1rem;
            height: 100%;
        }
        .kpi-label {
            font-size: 0.78rem;
            text-transform: uppercase;
            letter-spacing: 0.04em;
            color: #8698b3;
            margin-bottom: 0.35rem;
        }
        .kpi-value {
            font-size: 1.55rem;
            font-weight: 700;
            color: #f1f5f9;
            overflow-wrap: break-word;
            word-break: break-word;
        }
        .kpi-sub { font-size: 0.78rem; color: #6d8299; margin-top: 0.2rem; }

        .risk-badge {
            display: inline-block;
            padding: 0.35rem 0.9rem;
            border-radius: 999px;
            font-weight: 700;
            font-size: 0.95rem;
            letter-spacing: 0.03em;
            color: white;
        }
        .reason-item {
            background: #16202f;
            border-left: 3px solid #c0392b;
            padding: 0.55rem 0.8rem;
            border-radius: 6px;
            margin-bottom: 0.45rem;
            font-size: 0.92rem;
            color: #e2e8f0;
        }
        section[data-testid="stSidebar"] {
            background-color: #0b111c;
            border-right: 1px solid #1c2739;
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


def page_header(title: str, subtitle: str) -> None:
    st.markdown(
        f"""
        <div class="bg-header">
            <h1>{title}</h1>
            <p>{subtitle}</p>
        </div>
        """,
        unsafe_allow_html=True,
    )


def kpi_card(label: str, value: str, sub: str = "") -> str:
    return f"""
        <div class="kpi-card">
            <div class="kpi-label">{label}</div>
            <div class="kpi-value">{value}</div>
            <div class="kpi-sub">{sub}</div>
        </div>
    """


def risk_badge(level: str) -> str:
    color = RISK_COLORS[level]
    return f'<span class="risk-badge" style="background:{color};">{level} RISK</span>'


# --------------------------------------------------------------------------
# Cached data / model loading
# --------------------------------------------------------------------------
@st.cache_data(show_spinner="Loading transaction data...")
def load_scored_data() -> pd.DataFrame:
    df = pd.read_csv(DATA_PATH, parse_dates=["transaction_date"])
    predictor = load_predictor()
    scored = predictor.predict_dataframe(df)
    scored = analytics.score_dataframe_risk(scored)
    return scored


@st.cache_resource(show_spinner="Loading fraud model...")
def load_predictor() -> FraudPredictor:
    return FraudPredictor()


@st.cache_resource(show_spinner=False)
def load_metadata() -> dict:
    import joblib

    return joblib.load(os.path.join(BASE_DIR, "models", "metadata.pkl"))


def data_available() -> bool:
    model_path = os.path.join(BASE_DIR, "models", "fraud_model.pkl")
    return os.path.exists(DATA_PATH) and os.path.exists(model_path)


# --------------------------------------------------------------------------
# Risk gauge
# --------------------------------------------------------------------------
def risk_gauge(score: int, level: str) -> go.Figure:
    fig = go.Figure(
        go.Indicator(
            mode="gauge+number",
            value=score,
            number={"suffix": " / 100", "font": {"color": "#f1f5f9", "size": 34}},
            gauge={
                "axis": {"range": [0, 100], "tickcolor": "#94a3b8"},
                "bar": {"color": RISK_COLORS[level]},
                "bgcolor": "#131c2e",
                "borderwidth": 0,
                "steps": [
                    {"range": [0, 30], "color": "rgba(27,138,90,0.25)"},
                    {"range": [30, 65], "color": "rgba(196,127,23,0.25)"},
                    {"range": [65, 100], "color": "rgba(192,57,43,0.25)"},
                ],
            },
        )
    )
    fig.update_layout(
        paper_bgcolor="rgba(0,0,0,0)",
        font={"color": "#e2e8f0"},
        height=280,
        margin=dict(l=20, r=20, t=30, b=10),
    )
    return fig


# --------------------------------------------------------------------------
# Pages
# --------------------------------------------------------------------------
def page_executive_dashboard(df: pd.DataFrame) -> None:
    page_header(
        "Executive Dashboard",
        "Portfolio-level view of transaction volume, fraud exposure, and risk concentration.",
    )

    kpis = analytics.compute_kpis(df)
    row1 = st.columns(3)
    row1[0].markdown(kpi_card("Total Transactions", f"{kpis['total_transactions']:,}"), unsafe_allow_html=True)
    row1[1].markdown(kpi_card("Total Value", f"${kpis['total_value']:,.0f}"), unsafe_allow_html=True)
    row1[2].markdown(kpi_card("Fraudulent Transactions", f"{kpis['fraudulent_transactions']:,}"), unsafe_allow_html=True)

    st.write("")
    row2 = st.columns(3)
    row2[0].markdown(kpi_card("Fraud Rate", f"{kpis['fraud_rate']*100:.2f}%"), unsafe_allow_html=True)
    row2[1].markdown(kpi_card("High-Risk Transactions", f"{kpis['high_risk_transactions']:,}"), unsafe_allow_html=True)
    row2[2].markdown(kpi_card("Estimated Fraud Value", f"${kpis['estimated_fraud_value']:,.0f}"), unsafe_allow_html=True)

    st.write("")
    c1, c2 = st.columns(2)
    with c1:
        st.subheader("Fraud vs. Legitimate")
        counts = analytics.fraud_vs_legit_counts(df)
        fig = px.pie(
            counts, names="label", values="count", hole=0.55,
            color="label",
            color_discrete_map={"Legitimate": "#1b8a5a", "Fraudulent": "#c0392b"},
        )
        fig.update_layout(paper_bgcolor="rgba(0,0,0,0)", font_color="#e2e8f0", height=340)
        st.plotly_chart(fig, use_container_width=True)

    with c2:
        st.subheader("Risk Level Distribution")
        risk_dist = analytics.risk_distribution(df)
        fig = px.bar(
            risk_dist, x="risk_level", y="count", color="risk_level",
            color_discrete_map=RISK_COLORS,
            category_orders={"risk_level": ["LOW", "MEDIUM", "HIGH"]},
        )
        fig.update_layout(paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
                           font_color="#e2e8f0", height=340, showlegend=False)
        st.plotly_chart(fig, use_container_width=True)

    c3, c4 = st.columns(2)
    with c3:
        st.subheader("Fraud by Merchant Category")
        cat = analytics.fraud_by_category(df, "merchant_category")
        fig = px.bar(
            cat, x="merchant_category", y="fraud_count",
            color="fraud_rate", color_continuous_scale="Reds",
        )
        fig.update_layout(paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
                           font_color="#e2e8f0", height=340, xaxis_tickangle=-35)
        st.plotly_chart(fig, use_container_width=True)

    with c4:
        st.subheader("Fraud by Hour of Day")
        by_hour = analytics.fraud_by_hour(df)
        fig = px.line(
            by_hour, x="transaction_hour", y="fraud_rate", markers=True,
        )
        fig.update_traces(line_color="#c0392b")
        fig.update_layout(paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
                           font_color="#e2e8f0", height=340)
        st.plotly_chart(fig, use_container_width=True)

    c5, c6 = st.columns(2)
    with c5:
        st.subheader("Transaction Amount Distribution")
        amt = analytics.amount_distribution(df)
        amt["label"] = amt["fraud"].map({0: "Legitimate", 1: "Fraudulent"})
        fig = px.histogram(
            amt, x="transaction_amount", color="label", nbins=60,
            barmode="overlay", log_y=True,
            color_discrete_map={"Legitimate": "#1b8a5a", "Fraudulent": "#c0392b"},
        )
        fig.update_layout(paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
                           font_color="#e2e8f0", height=340)
        st.plotly_chart(fig, use_container_width=True)

    with c6:
        st.subheader("Transactions Over Time")
        ts = analytics.transactions_over_time(df)
        fig = go.Figure()
        fig.add_trace(go.Scatter(x=ts["transaction_date"], y=ts["total"], name="Total", line=dict(color="#3b82f6")))
        fig.add_trace(go.Scatter(x=ts["transaction_date"], y=ts["fraud_count"], name="Fraud", line=dict(color="#c0392b")))
        fig.update_layout(paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
                           font_color="#e2e8f0", height=340, legend=dict(orientation="h"))
        st.plotly_chart(fig, use_container_width=True)

    c7, c8 = st.columns(2)
    with c7:
        st.subheader("Top Risky Customers")
        top_cust = analytics.top_risky_customers(df)
        st.dataframe(
            top_cust.rename(columns={
                "customer_id": "Customer", "total_transactions": "Transactions",
                "fraud_count": "Fraud Count", "total_spent": "Total Spent",
                "fraud_rate": "Fraud Rate",
            }).style.format({"Total Spent": "${:,.0f}", "Fraud Rate": "{:.1%}"}),
            use_container_width=True, hide_index=True,
        )

    with c8:
        st.subheader("Top Risky Merchant Categories")
        top_cat = analytics.top_risky_categories(df)
        st.dataframe(
            top_cat.rename(columns={
                "merchant_category": "Category", "total": "Transactions",
                "fraud_count": "Fraud Count", "fraud_rate": "Fraud Rate",
            }).style.format({"Fraud Rate": "{:.1%}"}),
            use_container_width=True, hide_index=True,
        )


def page_transaction_risk_checker(predictor: FraudPredictor) -> None:
    page_header(
        "Transaction Risk Checker",
        "Score a single transaction in real time and see exactly why it was flagged.",
    )

    with st.form("risk_checker_form"):
        c1, c2, c3 = st.columns(3)
        with c1:
            transaction_amount = st.number_input("Transaction amount ($)", min_value=1.0, value=250.0, step=10.0)
            customer_avg_transaction_amount = st.number_input(
                "Customer average spending ($)", min_value=1.0, value=180.0, step=10.0
            )
            customer_balance = st.number_input("Customer balance ($)", min_value=0.0, value=5000.0, step=100.0)
            transaction_hour = st.slider("Transaction hour (24h)", 0, 23, 14)

        with c2:
            merchant_category = st.selectbox("Merchant category", MERCHANT_CATEGORIES)
            transaction_type = st.selectbox("Transaction type", TRANSACTION_TYPES)
            device_type = st.selectbox("Device type", DEVICE_TYPES)
            city = st.selectbox("Transaction city", CITIES)

        with c3:
            distance_from_home_km = st.number_input("Distance from home (km)", min_value=0.0, value=5.0, step=1.0)
            account_age_days = st.number_input("Account age (days)", min_value=1, value=900, step=10)
            transactions_last_1_hour = st.number_input("Transactions in last 1 hour", min_value=0, value=0, step=1)
            transactions_last_24_hours = st.number_input("Transactions in last 24 hours", min_value=0, value=2, step=1)

        c4, c5, c6 = st.columns(3)
        with c4:
            days_since_last_transaction = st.number_input("Days since last transaction", min_value=0.0, value=1.0, step=0.5)
        with c5:
            failed_transactions_last_24h = st.number_input("Failed transactions (24h)", min_value=0, value=0, step=1)
        with c6:
            is_new_device = st.selectbox("New device?", ["No", "Yes"]) == "Yes"

        c7, c8 = st.columns(2)
        with c7:
            international_transaction = st.selectbox("International transaction?", ["No", "Yes"]) == "Yes"
        with c8:
            weekend_transaction = st.selectbox("Weekend transaction?", ["No", "Yes"]) == "Yes"

        submitted = st.form_submit_button("Analyze Transaction", use_container_width=True, type="primary")

    if not submitted:
        st.info("Fill in the transaction details above and click **Analyze Transaction**.")
        return

    transaction = {
        "transaction_amount": transaction_amount,
        "customer_avg_transaction_amount": customer_avg_transaction_amount,
        "customer_balance": customer_balance,
        "transaction_hour": transaction_hour,
        "merchant_category": merchant_category,
        "transaction_type": transaction_type,
        "device_type": device_type,
        "city": city,
        "distance_from_home_km": distance_from_home_km,
        "account_age_days": account_age_days,
        "transactions_last_1_hour": transactions_last_1_hour,
        "transactions_last_24_hours": transactions_last_24_hours,
        "days_since_last_transaction": days_since_last_transaction,
        "failed_transactions_last_24h": failed_transactions_last_24h,
        "is_new_device": int(is_new_device),
        "international_transaction": int(international_transaction),
        "weekend_transaction": int(weekend_transaction),
    }

    probability, features = predictor.predict_single(transaction)
    assessment = risk_engine.assess(probability, features.to_dict())

    st.write("")
    r1, r2 = st.columns([1, 1.2])
    with r1:
        st.plotly_chart(risk_gauge(assessment.risk_score, assessment.risk_level), use_container_width=True)
        st.markdown(risk_badge(assessment.risk_level), unsafe_allow_html=True)

    with r2:
        prediction_label = "Potential Fraud" if probability >= 0.5 else "Likely Legitimate"
        st.markdown(
            f"""
            <div class="kpi-card">
                <div class="kpi-label">Fraud Probability</div>
                <div class="kpi-value">{probability*100:.1f}%</div>
                <div class="kpi-sub" style="margin-top:0.6rem;">Prediction: <b>{prediction_label}</b></div>
                <div class="kpi-sub">Risk Score: <b>{assessment.risk_score} / 100</b></div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    st.write("")
    st.subheader("Why this transaction was flagged")
    for reason in assessment.reasons:
        st.markdown(f'<div class="reason-item">{reason}</div>', unsafe_allow_html=True)


def page_fraud_analytics(df: pd.DataFrame) -> None:
    page_header(
        "Fraud Analytics",
        "Deeper cuts of fraud behavior across transaction type, device, and geography.",
    )

    c1, c2 = st.columns(2)
    with c1:
        st.subheader("Fraud by Transaction Type")
        by_type = analytics.fraud_by_category(df, "transaction_type")
        fig = px.bar(by_type, x="transaction_type", y="fraud_rate", color="fraud_rate", color_continuous_scale="Reds")
        fig.update_layout(paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)", font_color="#e2e8f0", height=340)
        st.plotly_chart(fig, use_container_width=True)

    with c2:
        st.subheader("Fraud by Device Type")
        by_device = analytics.fraud_by_category(df, "device_type")
        fig = px.bar(by_device, x="device_type", y="fraud_rate", color="fraud_rate", color_continuous_scale="Reds")
        fig.update_layout(paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)", font_color="#e2e8f0", height=340)
        st.plotly_chart(fig, use_container_width=True)

    c3, c4 = st.columns(2)
    with c3:
        st.subheader("Fraud by City")
        by_city = analytics.fraud_by_category(df, "city")
        fig = px.bar(by_city, x="city", y="fraud_count", color="fraud_rate", color_continuous_scale="Reds")
        fig.update_layout(paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)", font_color="#e2e8f0",
                           height=340, xaxis_tickangle=-35)
        st.plotly_chart(fig, use_container_width=True)

    with c4:
        st.subheader("New Device vs. Fraud")
        nd = df.groupby("is_new_device")["fraud"].agg(total="count", fraud_count="sum").reset_index()
        nd["is_new_device"] = nd["is_new_device"].map({0: "Existing Device", 1: "New Device"})
        nd["fraud_rate"] = nd["fraud_count"] / nd["total"]
        fig = px.bar(nd, x="is_new_device", y="fraud_rate", color="is_new_device",
                     color_discrete_map={"Existing Device": "#1b8a5a", "New Device": "#c0392b"})
        fig.update_layout(paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)", font_color="#e2e8f0",
                           height=340, showlegend=False)
        st.plotly_chart(fig, use_container_width=True)

    st.subheader("High-Risk Transaction Feed")
    high_risk = df[df["risk_level"] == "HIGH"].sort_values("fraud_probability", ascending=False)
    st.caption(f"{len(high_risk):,} transactions currently classified as HIGH risk.")
    display_cols = [
        "transaction_id", "customer_id", "transaction_date", "transaction_amount",
        "merchant_category", "fraud_probability", "risk_score", "risk_level", "fraud",
    ]
    st.dataframe(
        high_risk[display_cols].head(200).style.format(
            {"transaction_amount": "${:,.2f}", "fraud_probability": "{:.1%}"}
        ),
        use_container_width=True, hide_index=True,
    )


def page_customer_explorer(df: pd.DataFrame) -> None:
    page_header(
        "Customer Explorer",
        "Drill into an individual customer's transaction history and behavioral risk profile.",
    )

    customer_ids = sorted(df["customer_id"].unique().tolist())
    customer_id = st.selectbox("Select a customer", customer_ids)

    summary = analytics.customer_summary(df, customer_id)
    if not summary:
        st.warning("No transactions found for this customer.")
        return

    cols = st.columns(5)
    cols[0].markdown(kpi_card("Total Transactions", f"{summary['num_transactions']:,}"), unsafe_allow_html=True)
    cols[1].markdown(kpi_card("Total Spending", f"${summary['total_spending']:,.0f}"), unsafe_allow_html=True)
    cols[2].markdown(kpi_card("Avg Transaction", f"${summary['avg_transaction']:,.2f}"), unsafe_allow_html=True)
    cols[3].markdown(kpi_card("Fraudulent Txns", f"{summary['num_fraud']:,}"), unsafe_allow_html=True)
    cols[4].markdown(kpi_card("International Txns", f"{summary['num_international']:,}"), unsafe_allow_html=True)

    st.write("")
    c1, c2 = st.columns(2)
    with c1:
        st.subheader("Merchant Category Distribution")
        merch = summary["merchant_distribution"].reset_index()
        merch.columns = ["merchant_category", "count"]
        fig = px.pie(merch, names="merchant_category", values="count", hole=0.5)
        fig.update_layout(paper_bgcolor="rgba(0,0,0,0)", font_color="#e2e8f0", height=320)
        st.plotly_chart(fig, use_container_width=True)

    with c2:
        st.subheader("Device Usage")
        dev = summary["device_distribution"].reset_index()
        dev.columns = ["device_type", "count"]
        fig = px.bar(dev, x="device_type", y="count", color="count", color_continuous_scale="Blues")
        fig.update_layout(paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)", font_color="#e2e8f0", height=320)
        st.plotly_chart(fig, use_container_width=True)

    st.subheader("Transaction Timeline")
    timeline = summary["transactions"].sort_values("transaction_date")
    fig = px.scatter(
        timeline, x="transaction_date", y="transaction_amount",
        color=timeline["fraud"].map({0: "Legitimate", 1: "Fraudulent"}),
        color_discrete_map={"Legitimate": "#1b8a5a", "Fraudulent": "#c0392b"},
        size="risk_score" if "risk_score" in timeline.columns else None,
    )
    fig.update_layout(paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)", font_color="#e2e8f0", height=380)
    st.plotly_chart(fig, use_container_width=True)

    st.subheader("Full Transaction History")
    display_cols = [
        "transaction_id", "transaction_date", "transaction_amount", "merchant_category",
        "transaction_type", "device_type", "is_new_device", "distance_from_home_km",
        "international_transaction", "fraud_probability", "risk_level", "fraud",
    ]
    available_cols = [c for c in display_cols if c in timeline.columns]
    st.dataframe(
        timeline[available_cols].style.format(
            {"transaction_amount": "${:,.2f}", "fraud_probability": "{:.1%}"}
        ),
        use_container_width=True, hide_index=True,
    )


def page_model_performance(metadata: dict, predictor: FraudPredictor) -> None:
    page_header(
        "Model Performance",
        "How the Random Forest classifier performs on held-out test transactions.",
    )

    m1, m2, m3, m4, m5 = st.columns(5)
    m1.markdown(kpi_card("Accuracy", f"{metadata['accuracy']*100:.2f}%"), unsafe_allow_html=True)
    m2.markdown(kpi_card("Precision", f"{metadata['precision']*100:.2f}%"), unsafe_allow_html=True)
    m3.markdown(kpi_card("Recall", f"{metadata['recall']*100:.2f}%"), unsafe_allow_html=True)
    m4.markdown(kpi_card("F1 Score", f"{metadata['f1_score']*100:.2f}%"), unsafe_allow_html=True)
    m5.markdown(kpi_card("ROC-AUC", f"{metadata['roc_auc']*100:.2f}%"), unsafe_allow_html=True)

    st.write("")
    with st.expander("What do these metrics mean?"):
        st.markdown(
            """
- **Accuracy** — share of all transactions classified correctly. Misleading alone on
  an imbalanced fraud dataset, since predicting "legitimate" every time would still
  score high.
- **Precision** — of the transactions flagged as fraud, how many actually were fraud.
  High precision means fewer legitimate customers get incorrectly blocked.
- **Recall** — of the transactions that were actually fraud, how many the model caught.
  High recall means less fraud slips through undetected.
- **F1 Score** — the harmonic mean of precision and recall; a single number that
  balances the two.
- **ROC-AUC** — the model's ability to rank a random fraudulent transaction above a
  random legitimate one, across all thresholds. 0.5 is random guessing, 1.0 is perfect.
            """
        )

    c1, c2 = st.columns(2)
    with c1:
        st.subheader("Confusion Matrix")
        cm = np.array(metadata["confusion_matrix"])
        fig = px.imshow(
            cm, text_auto=True, color_continuous_scale="Blues",
            x=["Predicted Legitimate", "Predicted Fraud"],
            y=["Actual Legitimate", "Actual Fraud"],
        )
        fig.update_layout(paper_bgcolor="rgba(0,0,0,0)", font_color="#e2e8f0", height=380)
        st.plotly_chart(fig, use_container_width=True)

    with c2:
        st.subheader("ROC Curve")
        roc = metadata["roc_curve"]
        fig = go.Figure()
        fig.add_trace(go.Scatter(x=roc["fpr"], y=roc["tpr"], name="Model",
                                  line=dict(color="#3b82f6", width=3)))
        fig.add_trace(go.Scatter(x=[0, 1], y=[0, 1], name="Random", line=dict(color="#64748b", dash="dash")))
        fig.update_layout(
            paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)", font_color="#e2e8f0",
            height=380, xaxis_title="False Positive Rate", yaxis_title="True Positive Rate",
        )
        st.plotly_chart(fig, use_container_width=True)

    st.subheader("Feature Importance")
    importances = predictor.feature_importances().head(15).sort_values()
    fig = px.bar(
        x=importances.values, y=importances.index, orientation="h",
        color=importances.values, color_continuous_scale="Blues",
        labels={"x": "Importance", "y": "Feature"},
    )
    fig.update_layout(paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)", font_color="#e2e8f0",
                       height=480, showlegend=False, coloraxis_showscale=False)
    st.plotly_chart(fig, use_container_width=True)

    st.caption(
        "Feature importance reflects how much each feature reduces impurity across "
        "the Random Forest's decision trees — higher bars mean the feature was more "
        "influential in separating fraudulent from legitimate transactions."
    )


def page_about() -> None:
    page_header("About BankGuard", "Project overview, scope, and disclaimer.")

    st.markdown(
        """
### BankGuard — Banking Transaction Risk Intelligence Platform

BankGuard is an independent educational portfolio project that simulates a
transaction-monitoring and fraud-detection workflow similar to what large
financial institutions use, built entirely on **synthetic data** with
**classical machine learning** (scikit-learn's `RandomForestClassifier`) —
no deep learning, no LLM APIs, no paid services.

**What it demonstrates:**
- End-to-end ML pipeline: synthetic data generation → feature engineering →
  model training/evaluation → deployment as an interactive app.
- A rule-based risk-explanation engine that turns model output into
  analyst-readable reasons, independent of the model's internals.
- A multi-page Streamlit application styled for a financial-analytics
  audience: executive KPIs, a live transaction scorer, fraud analytics,
  a customer-level drill-down, and model diagnostics.

### Disclaimer

> This project is an independent educational portfolio project inspired by
> common fraud detection and transaction-monitoring challenges in the
> financial services industry. It is not affiliated with, endorsed by, or
> built using proprietary data from any financial institution.

All transaction, customer, and account data in this application is
synthetically generated by [`generate_data.py`](generate_data.py) and does
not represent any real person, account, or institution.
        """
    )


# --------------------------------------------------------------------------
# Main
# --------------------------------------------------------------------------
def main() -> None:
    inject_css()

    if not data_available():
        st.error(
            "Model or data files are missing. Run the following from the project "
            "root before launching the app:\n\n"
            "```\npython generate_data.py\npython train_model.py\n```"
        )
        st.stop()

    with st.sidebar:
        st.markdown("## 🛡️ BankGuard")
        st.caption("Fraud & Risk Intelligence")
        page = st.radio(
            "Navigate",
            [
                "Executive Dashboard",
                "Transaction Risk Checker",
                "Fraud Analytics",
                "Customer Explorer",
                "Model Performance",
                "About Project",
            ],
            label_visibility="collapsed",
        )
        st.markdown("---")
        st.caption("Synthetic data · Educational project · Not affiliated with any bank.")

    predictor = load_predictor()

    if page == "Transaction Risk Checker":
        page_transaction_risk_checker(predictor)
        return

    if page == "About Project":
        page_about()
        return

    df = load_scored_data()

    if page == "Executive Dashboard":
        page_executive_dashboard(df)
    elif page == "Fraud Analytics":
        page_fraud_analytics(df)
    elif page == "Customer Explorer":
        page_customer_explorer(df)
    elif page == "Model Performance":
        metadata = load_metadata()
        page_model_performance(metadata, predictor)


if __name__ == "__main__":
    main()
