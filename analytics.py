"""
analytics.py
------------
Aggregation helpers for the Streamlit dashboards (Executive Dashboard,
Fraud Analytics, Customer Explorer). Keeping these as pure functions that
take/return DataFrames makes them easy to unit test and keeps app.py
focused on layout.
"""

from __future__ import annotations

import pandas as pd

import risk_engine


def compute_kpis(df: pd.DataFrame) -> dict:
    """Headline KPI numbers for the Executive Dashboard."""
    total_transactions = len(df)
    total_value = float(df["transaction_amount"].sum())
    fraud_mask = df["fraud"] == 1
    fraudulent_transactions = int(fraud_mask.sum())
    fraud_rate = fraudulent_transactions / total_transactions if total_transactions else 0.0
    estimated_fraud_value = float(df.loc[fraud_mask, "transaction_amount"].sum())

    if "risk_level" in df.columns:
        high_risk_transactions = int((df["risk_level"] == "HIGH").sum())
    else:
        high_risk_transactions = fraudulent_transactions

    return {
        "total_transactions": total_transactions,
        "total_value": total_value,
        "fraudulent_transactions": fraudulent_transactions,
        "fraud_rate": fraud_rate,
        "high_risk_transactions": high_risk_transactions,
        "estimated_fraud_value": estimated_fraud_value,
    }


def fraud_vs_legit_counts(df: pd.DataFrame) -> pd.DataFrame:
    counts = df["fraud"].map({0: "Legitimate", 1: "Fraudulent"}).value_counts()
    return counts.rename_axis("label").reset_index(name="count")


def fraud_by_category(df: pd.DataFrame, column: str = "merchant_category") -> pd.DataFrame:
    grouped = (
        df.groupby(column)["fraud"]
        .agg(total="count", fraud_count="sum")
        .reset_index()
    )
    grouped["fraud_rate"] = grouped["fraud_count"] / grouped["total"]
    return grouped.sort_values("fraud_count", ascending=False)


def fraud_by_hour(df: pd.DataFrame) -> pd.DataFrame:
    grouped = (
        df.groupby("transaction_hour")["fraud"]
        .agg(total="count", fraud_count="sum")
        .reset_index()
    )
    grouped["fraud_rate"] = grouped["fraud_count"] / grouped["total"]
    return grouped.sort_values("transaction_hour")


def amount_distribution(df: pd.DataFrame) -> pd.DataFrame:
    return df[["transaction_amount", "fraud"]].copy()


def risk_distribution(df: pd.DataFrame) -> pd.DataFrame:
    if "risk_level" not in df.columns:
        return pd.DataFrame(columns=["risk_level", "count"])
    counts = df["risk_level"].value_counts().reindex(["LOW", "MEDIUM", "HIGH"]).fillna(0)
    return counts.rename_axis("risk_level").reset_index(name="count")


def transactions_over_time(df: pd.DataFrame) -> pd.DataFrame:
    daily = (
        df.groupby("transaction_date")["fraud"]
        .agg(total="count", fraud_count="sum")
        .reset_index()
        .sort_values("transaction_date")
    )
    return daily


def top_risky_customers(df: pd.DataFrame, n: int = 10) -> pd.DataFrame:
    grouped = (
        df.groupby("customer_id")
        .agg(
            total_transactions=("transaction_id", "count"),
            fraud_count=("fraud", "sum"),
            total_spent=("transaction_amount", "sum"),
        )
        .reset_index()
    )
    grouped["fraud_rate"] = grouped["fraud_count"] / grouped["total_transactions"]
    grouped = grouped[grouped["fraud_count"] > 0]
    return grouped.sort_values(["fraud_count", "fraud_rate"], ascending=False).head(n)


def top_risky_categories(df: pd.DataFrame, n: int = 10) -> pd.DataFrame:
    return fraud_by_category(df).head(n)


def customer_summary(df: pd.DataFrame, customer_id: str) -> dict:
    cust_df = df[df["customer_id"] == customer_id].sort_values("transaction_date")
    if cust_df.empty:
        return {}

    return {
        "transactions": cust_df,
        "total_spending": float(cust_df["transaction_amount"].sum()),
        "avg_transaction": float(cust_df["transaction_amount"].mean()),
        "num_transactions": int(len(cust_df)),
        "num_fraud": int(cust_df["fraud"].sum()),
        "num_international": int(cust_df["international_transaction"].sum()),
        "num_new_device": int(cust_df["is_new_device"].sum()),
        "merchant_distribution": cust_df["merchant_category"].value_counts(),
        "device_distribution": cust_df["device_type"].value_counts(),
    }


def score_dataframe_risk(df: pd.DataFrame) -> pd.DataFrame:
    """Attach risk_score / risk_level columns using fraud_probability, for
    dataframes already scored by the model (used across the dashboards)."""
    out = df.copy()
    out["risk_score"] = out["fraud_probability"].apply(risk_engine.probability_to_score)
    out["risk_level"] = out["risk_score"].apply(risk_engine.score_to_level)
    return out
