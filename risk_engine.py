"""
risk_engine.py
--------------
Converts a raw fraud probability into a 0-100 risk score, a LOW/MEDIUM/HIGH
risk level, and a list of deterministic, human-readable reasons explaining
*why* a transaction looks risky.

The explanations are rule-based (not SHAP) so they stay fast, transparent,
and easy to audit — an important property for a system that would sit in
front of a human fraud analyst.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

# Thresholds chosen so that risk score buckets line up with how the model's
# probability output is distributed in practice: most legitimate traffic
# scores low, the model's decision boundary sits in the MEDIUM band, and
# HIGH is reserved for transactions the model is genuinely confident about.
LOW_RISK_MAX = 30
MEDIUM_RISK_MAX = 65

RISK_COLORS = {
    "LOW": "#1b8a5a",
    "MEDIUM": "#c47f17",
    "HIGH": "#c0392b",
}


@dataclass
class RiskAssessment:
    fraud_probability: float
    risk_score: int
    risk_level: str
    reasons: list[str] = field(default_factory=list)

    @property
    def color(self) -> str:
        return RISK_COLORS[self.risk_level]


def probability_to_score(probability: float) -> int:
    """Map a [0, 1] fraud probability onto a 0-100 risk score."""
    score = round(probability * 100)
    return int(max(0, min(100, score)))


def score_to_level(score: int) -> str:
    if score <= LOW_RISK_MAX:
        return "LOW"
    if score <= MEDIUM_RISK_MAX:
        return "MEDIUM"
    return "HIGH"


def generate_reasons(features: dict[str, Any]) -> list[str]:
    """Build a ranked list of plain-English reasons a transaction is risky.

    `features` should contain both the raw transaction fields and the
    engineered fields produced by `predictor.engineer_features`.
    """
    reasons: list[str] = []

    amount_ratio = float(features.get("amount_ratio", 1.0))
    if amount_ratio >= 2:
        reasons.append(
            f"Transaction amount is {amount_ratio:.1f}x higher than the "
            "customer's normal spending."
        )

    if int(features.get("is_new_device", 0)) == 1:
        reasons.append("A new, previously unseen device is being used.")

    distance = float(features.get("distance_from_home_km", 0))
    if distance >= 100:
        reasons.append(
            f"Transaction originated {distance:,.0f} km away from the "
            "customer's typical location."
        )

    txn_1h = int(features.get("transactions_last_1_hour", 0))
    if txn_1h >= 3:
        reasons.append(f"{txn_1h} transactions were made in the previous hour.")

    txn_24h = int(features.get("transactions_last_24_hours", 0))
    if txn_24h >= 8:
        reasons.append(f"{txn_24h} transactions were made in the previous 24 hours.")

    hour = int(features.get("transaction_hour", 12))
    if hour <= 5 or hour == 23:
        reasons.append(
            f"Transaction occurred during unusual banking hours ({hour:02d}:00)."
        )

    failed = int(features.get("failed_transactions_last_24h", 0))
    if failed >= 2:
        reasons.append(
            f"{failed} failed transaction attempts occurred in the last 24 hours."
        )

    if int(features.get("international_transaction", 0)) == 1:
        reasons.append("This is an international transaction.")

    account_age = float(features.get("account_age_days", 9999))
    if account_age < 60 and amount_ratio >= 3:
        reasons.append(
            f"A very new account ({account_age:.0f} days old) is conducting an "
            "unusually large transaction."
        )

    balance = features.get("customer_balance")
    amount = features.get("transaction_amount")
    if balance is not None and amount is not None and balance > 0:
        if amount >= 0.75 * balance:
            reasons.append(
                "Transaction amount represents a large share of the customer's "
                "available balance."
            )

    if not reasons:
        reasons.append(
            "No strong individual risk indicators detected; probability is "
            "driven by a combination of smaller factors."
        )

    return reasons


def assess(probability: float, features: dict[str, Any]) -> RiskAssessment:
    """End-to-end: probability + features -> full risk assessment."""
    score = probability_to_score(probability)
    level = score_to_level(score)
    reasons = generate_reasons(features)
    return RiskAssessment(
        fraud_probability=probability,
        risk_score=score,
        risk_level=level,
        reasons=reasons,
    )
