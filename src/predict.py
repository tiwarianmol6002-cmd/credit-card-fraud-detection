"""
Credit Card Fraud Detection — Inference
Load the trained model and score new transactions.
"""

import joblib
import numpy as np
import pandas as pd


MODEL_PATH  = "models/fraud_rf_model.joblib"
SCALER_PATH = "models/scaler.joblib"
THRESHOLD   = 0.50


def load_artifacts():
    model  = joblib.load(MODEL_PATH)
    scaler = joblib.load(SCALER_PATH)
    return model, scaler


def preprocess_transaction(txn: dict, scaler, feature_order: list) -> np.ndarray:
    """
    Transform a raw transaction dict into a scaled feature vector.

    Parameters
    ----------
    txn          : Raw transaction, e.g. {"amount": 250.0, "hour": 2, ...}
    scaler       : Fitted StandardScaler
    feature_order: Column order the model was trained on
    """
    df = pd.DataFrame([txn])

    # Feature engineering (must mirror train.py)
    df["log_amount"]    = np.log1p(df["amount"])
    df["hour_sin"]      = np.sin(2 * np.pi * df["hour"] / 24)
    df["hour_cos"]      = np.cos(2 * np.pi * df["hour"] / 24)
    df["amount_zscore"] = 0.0   # can't compute per-category z-score at inference
    df["is_night"]      = df["hour"].between(0, 5).astype(int)
    df.drop(columns=["hour"], inplace=True)

    # One-hot encode merchant category
    df = pd.get_dummies(df, columns=["merchant_category"], drop_first=True)

    # Align to training feature order (fill missing cols with 0)
    df = df.reindex(columns=feature_order, fill_value=0)

    return scaler.transform(df)


def predict(txn: dict) -> dict:
    """
    Score a single transaction.

    Returns
    -------
    dict with keys: fraud_probability, is_fraud, risk_level
    """
    model, scaler = load_artifacts()
    # Feature order must match what was saved during training
    feature_order = model.feature_names_in_.tolist()

    X = preprocess_transaction(txn, scaler, feature_order)
    prob = model.predict_proba(X)[0, 1]
    flag = bool(prob >= THRESHOLD)

    risk = "HIGH" if prob >= 0.75 else "MEDIUM" if prob >= 0.40 else "LOW"

    return {
        "fraud_probability": round(float(prob), 4),
        "is_fraud":          flag,
        "risk_level":        risk,
    }


# ── Demo ─────────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    sample_transactions = [
        {
            "amount": 35.50, "hour": 14,
            "distance_from_home": 2.1, "card_age_days": 730,
            "merchant_category": "grocery",
            "v1": 0.1, "v2": 0.05, "v3": -0.1, "v4": 0.0, "v5": 0.2,
        },
        {
            "amount": 2800.00, "hour": 3,
            "distance_from_home": 450.0, "card_age_days": 12,
            "merchant_category": "online",
            "v1": -2.5, "v2": 1.8, "v3": -1.5, "v4": 2.0, "v5": -1.0,
        },
    ]

    for i, txn in enumerate(sample_transactions, 1):
        result = predict(txn)
        print(f"\nTransaction {i}")
        print(f"  Amount  : ${txn['amount']:.2f}")
        print(f"  Category: {txn['merchant_category']}")
        print(f"  Hour    : {txn['hour']:02d}:00")
        print(f"  → Fraud probability : {result['fraud_probability']:.2%}")
        print(f"  → Predicted as fraud: {result['is_fraud']}")
        print(f"  → Risk level        : {result['risk_level']}")
