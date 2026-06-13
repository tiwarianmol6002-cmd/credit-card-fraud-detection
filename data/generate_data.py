"""
Synthetic Credit Card Transaction Dataset Generator
Produces a realistic imbalanced dataset for fraud detection.
"""

import numpy as np
import pandas as pd


def generate_fraud_dataset(
    n_samples: int = 50_000,
    fraud_ratio: float = 0.05,
    random_state: int = 42,
) -> pd.DataFrame:
    """
    Generate synthetic credit card transactions.

    Features
    --------
    amount              : Transaction amount in USD
    hour                : Hour of day (0–23)
    distance_from_home  : km from cardholder's home city
    card_age_days       : Age of card in days
    merchant_category   : Type of merchant
    v1 … v5             : PCA-style anonymised behavioural components
    is_fraud            : 1 = fraudulent, 0 = legitimate
    """
    rng = np.random.default_rng(random_state)

    n_fraud = int(n_samples * fraud_ratio)
    n_legit = n_samples - n_fraud

    # ── Legitimate transactions ──────────────────────────────────────────────
    legit = pd.DataFrame({
        "amount": rng.lognormal(mean=3.5, sigma=1.2, size=n_legit).clip(1, 5000),
        "hour":   rng.integers(0, 24, size=n_legit),
        "distance_from_home": rng.exponential(scale=15, size=n_legit).clip(0, 500),
        "card_age_days":      rng.integers(30, 3650, size=n_legit),
        "merchant_category":  rng.choice(
            ["retail", "restaurant", "gas", "travel", "grocery", "online", "atm"],
            size=n_legit,
            p=[0.25, 0.20, 0.15, 0.10, 0.15, 0.10, 0.05],
        ),
        "v1": rng.normal(0.1,  0.8, n_legit),
        "v2": rng.normal(0.05, 0.6, n_legit),
        "v3": rng.normal(-0.1, 0.9, n_legit),
        "v4": rng.normal(0.0,  0.7, n_legit),
        "v5": rng.normal(0.2,  0.5, n_legit),
        "is_fraud": 0,
    })

    # ── Fraudulent transactions ──────────────────────────────────────────────
    fraud = pd.DataFrame({
        # Fraud tends to be higher amount, odd hours, far from home
        "amount": rng.lognormal(mean=5.0, sigma=1.0, size=n_fraud).clip(50, 8000),
        "hour":   rng.choice(
            list(range(0, 6)) + list(range(20, 24)),
            size=n_fraud,
        ),
        "distance_from_home": rng.exponential(scale=80, size=n_fraud).clip(0, 2000),
        "card_age_days":      rng.integers(1, 365, size=n_fraud),
        "merchant_category":  rng.choice(
            ["online", "atm", "travel", "retail", "restaurant", "gas", "grocery"],
            size=n_fraud,
            p=[0.30, 0.20, 0.18, 0.12, 0.08, 0.07, 0.05],
        ),
        "v1": rng.normal(-2.5, 1.2, n_fraud),
        "v2": rng.normal(1.8,  0.9, n_fraud),
        "v3": rng.normal(-1.5, 1.1, n_fraud),
        "v4": rng.normal(2.0,  0.8, n_fraud),
        "v5": rng.normal(-1.0, 0.7, n_fraud),
        "is_fraud": 1,
    })

    df = pd.concat([legit, fraud], ignore_index=True)
    df = df.sample(frac=1, random_state=random_state).reset_index(drop=True)
    return df


if __name__ == "__main__":
    df = generate_fraud_dataset()
    print(df.head())
    print(f"\nShape: {df.shape}")
    print(df["is_fraud"].value_counts(normalize=True).rename("fraction"))
    df.to_csv("data/transactions.csv", index=False)
    print("Saved → data/transactions.csv")
