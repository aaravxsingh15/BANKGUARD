"""
generate_data.py
-----------------
Generates a realistic SYNTHETIC banking transaction dataset for BankGuard.

No real banking data, customer records, or proprietary information is used
anywhere in this project. Every transaction is produced by a statistical
simulation designed to *resemble* the kinds of patterns large financial
institutions look for when monitoring transactions for fraud (unusual
amounts, new devices, odd hours, high velocity, geographic anomalies, etc.).

Run directly to (re)build data/transactions.csv:
    python generate_data.py
"""

from __future__ import annotations

import os

import numpy as np
import pandas as pd

RANDOM_SEED = 42
N_CUSTOMERS = 1800
N_TRANSACTIONS = 25_000
TARGET_FRAUD_RATE = 0.035  # ~3.5%, within the requested 2-5% band

MERCHANT_CATEGORIES = [
    "grocery",
    "electronics",
    "travel",
    "dining",
    "utilities",
    "entertainment",
    "healthcare",
    "online_retail",
    "fuel",
    "jewelry",
    "cash_withdrawal",
    "money_transfer",
]

TRANSACTION_TYPES = [
    "purchase",
    "online_payment",
    "atm_withdrawal",
    "wire_transfer",
    "pos_payment",
    "bill_payment",
]

DEVICE_TYPES = ["mobile_app", "web_browser", "atm", "pos_terminal", "phone_banking"]

CITIES = [
    "New York",
    "Chicago",
    "Houston",
    "Phoenix",
    "Philadelphia",
    "San Antonio",
    "San Diego",
    "Dallas",
    "Austin",
    "Columbus",
    "Charlotte",
    "Seattle",
    "Denver",
    "Boston",
    "Atlanta",
]

# Merchant categories that are disproportionately used in fraud rings.
HIGH_RISK_CATEGORIES = {"jewelry", "money_transfer", "cash_withdrawal", "electronics"}


def _rng(seed: int = RANDOM_SEED) -> np.random.Generator:
    return np.random.default_rng(seed)


def _build_customer_profiles(rng: np.random.Generator) -> pd.DataFrame:
    """Create one synthetic behavioural profile per customer."""
    customer_ids = np.array([f"CUST{100000 + i}" for i in range(N_CUSTOMERS)])

    # Average spend follows a log-normal distribution (most customers spend
    # modestly, a smaller number spend a lot).
    avg_amount = rng.lognormal(mean=4.0, sigma=0.85, size=N_CUSTOMERS).clip(8, 4000)

    account_age_days = rng.integers(30, 4000, size=N_CUSTOMERS)
    home_city = rng.choice(CITIES, size=N_CUSTOMERS)
    primary_device = rng.choice(
        DEVICE_TYPES, size=N_CUSTOMERS, p=[0.45, 0.30, 0.08, 0.12, 0.05]
    )
    balance = rng.lognormal(mean=8.2, sigma=1.1, size=N_CUSTOMERS).clip(50, 500_000)

    # A small slice of customers behave more erratically (proxy for
    # higher-risk segments), which keeps the fraud task from being trivial.
    volatility = rng.beta(a=2, b=6, size=N_CUSTOMERS)

    return pd.DataFrame(
        {
            "customer_id": customer_ids,
            "customer_avg_transaction_amount": avg_amount,
            "account_age_days": account_age_days,
            "home_city": home_city,
            "primary_device": primary_device,
            "customer_balance": balance,
            "volatility": volatility,
        }
    )


def _sigmoid(x: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-x))


def _calibrate_threshold(
    latent: np.ndarray, target_rate: float, slope: float = 1.15
) -> float:
    """Binary-search the sigmoid midpoint so the *expected* fraud rate
    (mean predicted probability across all transactions) matches
    target_rate as closely as possible."""
    lo, hi = float(latent.min() - 5), float(latent.max() + 5)
    for _ in range(60):
        mid = (lo + hi) / 2
        rate = _sigmoid((latent - mid) * slope).mean()
        if rate > target_rate:
            lo = mid
        else:
            hi = mid
    return (lo + hi) / 2


def generate_dataset(
    n_transactions: int = N_TRANSACTIONS, seed: int = RANDOM_SEED
) -> pd.DataFrame:
    rng = _rng(seed)
    customers = _build_customer_profiles(rng)

    # Sample which customer each transaction belongs to (some customers are
    # far more active than others).
    activity_weights = rng.dirichlet(np.full(N_CUSTOMERS, 0.6))
    customer_idx = rng.choice(N_CUSTOMERS, size=n_transactions, p=activity_weights)
    txn = customers.iloc[customer_idx].reset_index(drop=True)

    n = n_transactions
    transaction_id = np.array([f"TXN{1_000_000 + i}" for i in range(n)])

    # --- Core behavioural / contextual fields -----------------------------
    transaction_hour = rng.integers(0, 24, size=n)
    day_offset = rng.integers(0, 90, size=n)
    transaction_date = pd.Timestamp("2025-06-01") + pd.to_timedelta(day_offset, unit="D")
    weekend_transaction = transaction_date.dayofweek.isin([5, 6]).astype(int)

    merchant_category = rng.choice(
        MERCHANT_CATEGORIES,
        size=n,
        p=[0.20, 0.09, 0.05, 0.12, 0.08, 0.08, 0.06, 0.14, 0.08, 0.02, 0.04, 0.04],
    )
    transaction_type = rng.choice(TRANSACTION_TYPES, size=n)

    is_new_device = rng.random(n) < (0.05 + 0.10 * txn["volatility"].to_numpy())
    device_type = np.where(
        is_new_device,
        rng.choice(DEVICE_TYPES, size=n),
        txn["primary_device"].to_numpy(),
    )

    # Most transactions happen near home; a minority travel further.
    base_distance = rng.exponential(scale=8.0, size=n)
    travel_spike = rng.random(n) < (0.04 + 0.08 * txn["volatility"].to_numpy())
    distance_from_home_km = np.where(
        travel_spike, base_distance + rng.uniform(150, 2500, size=n), base_distance
    ).clip(0, 3000)

    city_changed = travel_spike | (rng.random(n) < 0.03)
    city = np.where(city_changed, rng.choice(CITIES, size=n), txn["home_city"].to_numpy())

    international_transaction = (
        (rng.random(n) < (0.015 + 0.05 * txn["volatility"].to_numpy()))
        | (distance_from_home_km > 1000)
    ).astype(int)

    # --- Amount: usually close to customer average, occasional spikes -----
    amount_multiplier = rng.lognormal(mean=0.0, sigma=0.55, size=n)
    spike = rng.random(n) < (0.03 + 0.10 * txn["volatility"].to_numpy())
    amount_multiplier = np.where(
        spike, amount_multiplier * rng.uniform(4, 15, size=n), amount_multiplier
    )
    transaction_amount = (
        txn["customer_avg_transaction_amount"].to_numpy() * amount_multiplier
    ).clip(1, 50_000)

    # --- Velocity features --------------------------------------------------
    velocity_pressure = rng.random(n) < (0.05 + 0.12 * txn["volatility"].to_numpy())
    transactions_last_1_hour = np.where(
        velocity_pressure,
        rng.poisson(5, size=n) + 1,
        rng.poisson(0.3, size=n),
    ).clip(0, 30)
    transactions_last_24_hours = (
        transactions_last_1_hour + rng.poisson(2.0, size=n)
    ).clip(0, 60)

    days_since_last_transaction = rng.exponential(scale=3.0, size=n).clip(0, 120)

    failed_pressure = rng.random(n) < (0.02 + 0.10 * txn["volatility"].to_numpy())
    failed_transactions_last_24h = np.where(
        failed_pressure, rng.poisson(3, size=n) + 1, rng.poisson(0.05, size=n)
    ).clip(0, 15)

    account_age_days = txn["account_age_days"].to_numpy()
    customer_balance = (
        txn["customer_balance"].to_numpy() * rng.uniform(0.6, 1.05, size=n)
    ).clip(0, None)

    # --- Latent fraud risk (overlapping, noisy — NOT perfectly separable) --
    amount_ratio = transaction_amount / np.maximum(
        txn["customer_avg_transaction_amount"].to_numpy(), 1.0
    )
    night_txn = ((transaction_hour >= 0) & (transaction_hour <= 5)).astype(int)
    new_account = (account_age_days < 60).astype(int)

    latent = (
        1.15 * np.log1p(amount_ratio)
        + 0.9 * is_new_device.astype(float)
        + 0.8 * night_txn
        + 0.9 * np.log1p(distance_from_home_km / 100)
        + 0.7 * np.log1p(transactions_last_1_hour)
        + 0.5 * np.log1p(failed_transactions_last_24h)
        + 0.6 * international_transaction
        + 1.1 * (new_account * (amount_ratio > 3))
        + 0.4 * np.isin(merchant_category, list(HIGH_RISK_CATEGORIES)).astype(float)
        + rng.normal(0, 1.35, size=n)  # noise: keeps patterns overlapping
    )

    midpoint = _calibrate_threshold(latent, TARGET_FRAUD_RATE, slope=1.15)
    fraud_probability = _sigmoid((latent - midpoint) * 1.15)
    fraud = (rng.random(n) < fraud_probability).astype(int)

    df = pd.DataFrame(
        {
            "transaction_id": transaction_id,
            "customer_id": txn["customer_id"].to_numpy(),
            "transaction_date": transaction_date.astype(str),
            "transaction_amount": transaction_amount.round(2),
            "transaction_hour": transaction_hour,
            "merchant_category": merchant_category,
            "transaction_type": transaction_type,
            "city": city,
            "device_type": device_type,
            "is_new_device": is_new_device.astype(int),
            "distance_from_home_km": distance_from_home_km.round(2),
            "customer_avg_transaction_amount": txn[
                "customer_avg_transaction_amount"
            ].to_numpy().round(2),
            "transactions_last_1_hour": transactions_last_1_hour.astype(int),
            "transactions_last_24_hours": transactions_last_24_hours.astype(int),
            "days_since_last_transaction": days_since_last_transaction.round(2),
            "account_age_days": account_age_days,
            "failed_transactions_last_24h": failed_transactions_last_24h.astype(int),
            "international_transaction": international_transaction,
            "weekend_transaction": weekend_transaction.astype(int),
            "customer_balance": customer_balance.round(2),
            "fraud": fraud,
        }
    )
    return df


def main() -> None:
    out_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data")
    os.makedirs(out_dir, exist_ok=True)
    out_path = os.path.join(out_dir, "transactions.csv")

    df = generate_dataset()
    df.to_csv(out_path, index=False)

    print("=" * 60)
    print("BankGuard synthetic data generation complete")
    print("=" * 60)
    print(f"Rows generated       : {len(df):,}")
    print(f"Unique customers      : {df['customer_id'].nunique():,}")
    print(f"Fraud rate            : {df['fraud'].mean() * 100:.2f}%")
    print(f"Fraudulent txns       : {df['fraud'].sum():,}")
    print(f"Legitimate txns       : {(df['fraud'] == 0).sum():,}")
    print(f"Median amount         : ${df['transaction_amount'].median():,.2f}")
    print(f"Mean amount (fraud)   : ${df.loc[df.fraud == 1, 'transaction_amount'].mean():,.2f}")
    print(f"Mean amount (legit)   : ${df.loc[df.fraud == 0, 'transaction_amount'].mean():,.2f}")
    print(f"Saved to              : {out_path}")
    print("=" * 60)


if __name__ == "__main__":
    main()
