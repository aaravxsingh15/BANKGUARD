"""
train_model.py
---------------
Trains the BankGuard fraud detection model: a RandomForestClassifier over
the engineered feature set defined in predictor.py.

Run:
    python train_model.py

Produces:
    models/fraud_model.pkl   - trained RandomForestClassifier
    models/encoders.pkl      - categorical label encoders
    models/metadata.pkl      - evaluation metrics + feature importances,
                                used by the Streamlit "Model Performance" page
"""

from __future__ import annotations

import os

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import train_test_split

from predictor import (
    MODEL_FEATURES,
    build_label_encoders,
    prepare_model_matrix,
)

RANDOM_SEED = 42
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_PATH = os.path.join(BASE_DIR, "data", "transactions.csv")
MODEL_DIR = os.path.join(BASE_DIR, "models")


def load_data() -> pd.DataFrame:
    if not os.path.exists(DATA_PATH):
        raise FileNotFoundError(
            f"{DATA_PATH} not found. Run `python generate_data.py` first."
        )
    return pd.read_csv(DATA_PATH)


def train() -> dict:
    os.makedirs(MODEL_DIR, exist_ok=True)
    df = load_data()

    # Encoders are fit on the full dataset's categorical vocabulary (not a
    # leak: category *names* like "grocery" or "mobile_app" are not derived
    # from the fraud label, unlike a target-encoding scheme would be).
    encoders = build_label_encoders(df)

    X = prepare_model_matrix(df, encoders)
    y = df["fraud"].astype(int)

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.25, stratify=y, random_state=RANDOM_SEED
    )

    model = RandomForestClassifier(
        n_estimators=300,
        max_depth=12,
        min_samples_split=10,
        min_samples_leaf=4,
        max_features="sqrt",
        class_weight="balanced",
        random_state=RANDOM_SEED,
        n_jobs=-1,
    )
    model.fit(X_train, y_train)

    y_pred = model.predict(X_test)
    y_proba = model.predict_proba(X_test)[:, 1]

    metrics = {
        "accuracy": accuracy_score(y_test, y_pred),
        "precision": precision_score(y_test, y_pred, zero_division=0),
        "recall": recall_score(y_test, y_pred, zero_division=0),
        "f1_score": f1_score(y_test, y_pred, zero_division=0),
        "roc_auc": roc_auc_score(y_test, y_proba),
        "confusion_matrix": confusion_matrix(y_test, y_pred).tolist(),
        "classification_report": classification_report(
            y_test, y_pred, zero_division=0, output_dict=True
        ),
        "n_train": int(len(X_train)),
        "n_test": int(len(X_test)),
        "fraud_rate_train": float(y_train.mean()),
        "fraud_rate_test": float(y_test.mean()),
    }

    fpr, tpr, _ = roc_curve(y_test, y_proba)
    metrics["roc_curve"] = {"fpr": fpr.tolist(), "tpr": tpr.tolist()}

    feature_importances = pd.Series(
        model.feature_importances_, index=MODEL_FEATURES
    ).sort_values(ascending=False)
    metrics["feature_importances"] = feature_importances.to_dict()

    joblib.dump(model, os.path.join(MODEL_DIR, "fraud_model.pkl"))
    joblib.dump(encoders, os.path.join(MODEL_DIR, "encoders.pkl"))
    joblib.dump(metrics, os.path.join(MODEL_DIR, "metadata.pkl"))

    return metrics


def print_report(metrics: dict) -> None:
    print("=" * 60)
    print("BankGuard Random Forest - Model Evaluation")
    print("=" * 60)
    print(f"Train rows        : {metrics['n_train']:,} (fraud rate {metrics['fraud_rate_train']*100:.2f}%)")
    print(f"Test rows         : {metrics['n_test']:,} (fraud rate {metrics['fraud_rate_test']*100:.2f}%)")
    print("-" * 60)
    print(f"Accuracy          : {metrics['accuracy']:.4f}")
    print(f"Precision         : {metrics['precision']:.4f}")
    print(f"Recall            : {metrics['recall']:.4f}")
    print(f"F1 Score          : {metrics['f1_score']:.4f}")
    print(f"ROC-AUC           : {metrics['roc_auc']:.4f}")
    print("-" * 60)
    print("Confusion Matrix (rows=actual, cols=predicted) [legit, fraud]:")
    cm = np.array(metrics["confusion_matrix"])
    print(cm)
    print("-" * 60)
    print("Top 10 feature importances:")
    for i, (feat, val) in enumerate(list(metrics["feature_importances"].items())[:10], start=1):
        print(f"  {i:>2}. {feat:<28} {val:.4f}")
    print("=" * 60)
    print("Saved model artifacts to models/")
    print("=" * 60)


if __name__ == "__main__":
    metrics = train()
    print_report(metrics)
