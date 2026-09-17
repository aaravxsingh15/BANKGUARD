"""
predictor.py
------------
Feature engineering shared by training and inference, plus the
`FraudPredictor` class used by the Streamlit app to score a single
transaction (or a batch of transactions) with the trained Random Forest
model.

Keeping feature engineering in one place (rather than duplicating it in
train_model.py and app.py) avoids train/serve skew.
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from typing import Any

import joblib
import numpy as np
import pandas as pd

MODEL_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "models")
MODEL_PATH = os.path.join(MODEL_DIR, "fraud_model.pkl")
ENCODERS_PATH = os.path.join(MODEL_DIR, "encoders.pkl")
METADATA_PATH = os.path.join(MODEL_DIR, "metadata.pkl")

CATEGORICAL_COLUMNS = [
    "merchant_category",
    "transaction_type",
    "city",
    "device_type",
]

# Final feature set fed to the Random Forest. Engineered features live
# alongside a handful of raw, non-leaky inputs.
MODEL_FEATURES = [
    "transaction_amount",
    "transaction_hour",
    "is_new_device",
    "distance_from_home_km",
    "transactions_last_1_hour",
    "transactions_last_24_hours",
    "days_since_last_transaction",
    "account_age_days",
    "failed_transactions_last_24h",
    "international_transaction",
    "weekend_transaction",
    "customer_balance",
    "amount_ratio",
    "transaction_velocity",
    "distance_risk",
    "account_age_risk",
    "night_transaction",
    "high_amount_indicator",
    "device_risk",
    "failed_attempt_risk",
    "merchant_category_enc",
    "transaction_type_enc",
    "city_enc",
    "device_type_enc",
]


def engineer_features(df: pd.DataFrame) -> pd.DataFrame:
    """Add derived risk-oriented features to a raw transaction dataframe.

    This function is intentionally leakage-free: every feature is computed
    from information that would be available *at the moment of the
    transaction* (customer history summaries, not the fraud label itself).
    """
    out = df.copy()

    safe_avg = out["customer_avg_transaction_amount"].replace(0, np.nan)
    out["amount_ratio"] = (out["transaction_amount"] / safe_avg).fillna(1.0).clip(0, 100)

    out["transaction_velocity"] = (
        out["transactions_last_1_hour"] + 0.5 * out["transactions_last_24_hours"]
    )

    out["distance_risk"] = np.log1p(out["distance_from_home_km"].clip(lower=0))

    out["account_age_risk"] = 1.0 / (1.0 + out["account_age_days"].clip(lower=0) / 30.0)

    out["night_transaction"] = out["transaction_hour"].apply(
        lambda h: 1 if (h <= 5 or h == 23) else 0
    )

    out["high_amount_indicator"] = (out["amount_ratio"] > 3).astype(int)

    out["device_risk"] = out["is_new_device"].astype(int)

    out["failed_attempt_risk"] = np.log1p(
        out["failed_transactions_last_24h"].clip(lower=0)
    )

    return out


def build_label_encoders(df: pd.DataFrame) -> dict[str, dict[str, int]]:
    """Build simple, deterministic label encodings for categorical columns."""
    encoders: dict[str, dict[str, int]] = {}
    for col in CATEGORICAL_COLUMNS:
        categories = sorted(df[col].astype(str).unique().tolist())
        encoders[col] = {cat: idx for idx, cat in enumerate(categories)}
    return encoders


def apply_label_encoders(
    df: pd.DataFrame, encoders: dict[str, dict[str, int]]
) -> pd.DataFrame:
    out = df.copy()
    for col in CATEGORICAL_COLUMNS:
        mapping = encoders[col]
        unseen_value = len(mapping)  # graceful fallback for unseen categories
        out[f"{col}_enc"] = out[col].astype(str).map(mapping).fillna(unseen_value).astype(int)
    return out


def prepare_model_matrix(
    df: pd.DataFrame, encoders: dict[str, dict[str, int]]
) -> pd.DataFrame:
    """Full pipeline: engineer features, encode categoricals, select columns."""
    featured = engineer_features(df)
    encoded = apply_label_encoders(featured, encoders)
    for col in MODEL_FEATURES:
        if col not in encoded.columns:
            encoded[col] = 0
    return encoded[MODEL_FEATURES]


@dataclass
class PredictionResult:
    fraud_prediction: int
    fraud_probability: float
    risk_score: int
    risk_level: str
    reasons: list[str]


class FraudPredictor:
    """Loads the trained artifacts and scores transactions."""

    def __init__(
        self,
        model_path: str = MODEL_PATH,
        encoders_path: str = ENCODERS_PATH,
        metadata_path: str = METADATA_PATH,
    ) -> None:
        if not os.path.exists(model_path):
            raise FileNotFoundError(
                f"Model not found at {model_path}. Run `python train_model.py` first."
            )
        self.model = joblib.load(model_path)
        self.encoders: dict[str, dict[str, int]] = joblib.load(encoders_path)
        self.metadata: dict[str, Any] = joblib.load(metadata_path)

    def predict_dataframe(self, df: pd.DataFrame) -> pd.DataFrame:
        """Score every row of a raw transaction dataframe, returning the
        original columns plus fraud_probability / fraud_prediction."""
        matrix = prepare_model_matrix(df, self.encoders)
        probabilities = self.model.predict_proba(matrix)[:, 1]
        predictions = (probabilities >= 0.5).astype(int)

        out = df.copy()
        out["fraud_probability"] = probabilities
        out["fraud_prediction"] = predictions
        return out

    def predict_single(self, transaction: dict[str, Any]) -> tuple[float, pd.Series]:
        """Score a single transaction supplied as a plain dict.

        Returns the fraud probability and the engineered feature row (useful
        for downstream risk-engine explanations).
        """
        df = pd.DataFrame([transaction])
        featured = engineer_features(df)
        matrix = prepare_model_matrix(df, self.encoders)
        probability = float(self.model.predict_proba(matrix)[0, 1])
        return probability, featured.iloc[0]

    def feature_importances(self) -> pd.Series:
        importances = pd.Series(self.model.feature_importances_, index=MODEL_FEATURES)
        return importances.sort_values(ascending=False)
