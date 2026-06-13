"""
Credit Card Fraud Detection — Random Forest Model
Train, evaluate, and save the fraud detection model.
"""

import os
import joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split, StratifiedKFold, cross_val_score
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import (
    classification_report, confusion_matrix,
    roc_auc_score, roc_curve, precision_recall_curve,
    average_precision_score, f1_score
)
from imblearn.over_sampling import SMOTE

from data.generate_data import generate_fraud_dataset


# ── Config ──────────────────────────────────────────────────────────────────
RANDOM_STATE   = 42
TEST_SIZE      = 0.20
N_SAMPLES      = 50_000
FRAUD_RATIO    = 0.05          # 5% fraud in synthetic data
THRESHOLD      = 0.50          # decision threshold (tune via PR curve)
MODEL_PATH     = "models/fraud_rf_model.joblib"
SCALER_PATH    = "models/scaler.joblib"


# ── 1. Load / generate data ─────────────────────────────────────────────────
def load_data():
    print("Generating synthetic dataset …")
    df = generate_fraud_dataset(n_samples=N_SAMPLES, fraud_ratio=FRAUD_RATIO,
                                random_state=RANDOM_STATE)
    print(f"  Total rows : {len(df):,}")
    print(f"  Fraud rows : {df['is_fraud'].sum():,}  "
          f"({df['is_fraud'].mean()*100:.1f}%)")
    return df


# ── 2. Feature engineering ───────────────────────────────────────────────────
def engineer_features(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()

    # Log-transform skewed amount
    df["log_amount"] = np.log1p(df["amount"])

    # Cyclical encoding for hour (sin/cos so 23→0 is continuous)
    df["hour_sin"] = np.sin(2 * np.pi * df["hour"] / 24)
    df["hour_cos"] = np.cos(2 * np.pi * df["hour"] / 24)

    # Amount z-score per merchant category
    df["amount_zscore"] = df.groupby("merchant_category")["amount"] \
                            .transform(lambda x: (x - x.mean()) / (x.std() + 1e-9))

    # High-risk hour flag (midnight–5 am)
    df["is_night"] = df["hour"].between(0, 5).astype(int)

    # Drop raw columns replaced by engineered ones
    df.drop(columns=["hour"], inplace=True)

    return df


# ── 3. Train / test split ────────────────────────────────────────────────────
def split_data(df: pd.DataFrame):
    feature_cols = [c for c in df.columns if c != "is_fraud"]
    X = pd.get_dummies(df[feature_cols], columns=["merchant_category"], drop_first=True)
    y = df["is_fraud"]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=TEST_SIZE, stratify=y, random_state=RANDOM_STATE
    )
    print(f"\nTrain: {len(X_train):,} rows | Test: {len(X_test):,} rows")
    return X_train, X_test, y_train, y_test, X.columns.tolist()


# ── 4. Scale + SMOTE ─────────────────────────────────────────────────────────
def preprocess(X_train, X_test, y_train):
    scaler = StandardScaler()
    X_train_sc = scaler.fit_transform(X_train)
    X_test_sc  = scaler.transform(X_test)

    # SMOTE only on training data to avoid data leakage
    sm = SMOTE(random_state=RANDOM_STATE)
    X_res, y_res = sm.fit_resample(X_train_sc, y_train)
    print(f"After SMOTE — fraud: {y_res.sum():,} / legit: {(y_res==0).sum():,}")

    joblib.dump(scaler, SCALER_PATH)
    print(f"Scaler saved → {SCALER_PATH}")
    return X_res, X_test_sc, y_res, scaler


# ── 5. Train Random Forest ───────────────────────────────────────────────────
def train_model(X_train, y_train):
    print("\nTraining Random Forest …")
    model = RandomForestClassifier(
        n_estimators     = 300,
        max_depth        = 12,
        min_samples_leaf = 4,
        max_features     = "sqrt",
        class_weight     = "balanced",   # extra guard against imbalance
        n_jobs           = -1,
        random_state     = RANDOM_STATE,
    )
    model.fit(X_train, y_train)

    # Quick cross-val sanity check on training data
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
    cv_scores = cross_val_score(model, X_train, y_train, cv=cv,
                                scoring="roc_auc", n_jobs=-1)
    print(f"CV AUC-ROC: {cv_scores.mean():.4f} ± {cv_scores.std():.4f}")

    joblib.dump(model, MODEL_PATH)
    print(f"Model saved → {MODEL_PATH}")
    return model


# ── 6. Evaluate ──────────────────────────────────────────────────────────────
def evaluate(model, X_test, y_test, feature_names):
    y_prob = model.predict_proba(X_test)[:, 1]
    y_pred = (y_prob >= THRESHOLD).astype(int)

    print("\n── Classification Report ──────────────────────────────────")
    print(classification_report(y_test, y_pred, target_names=["Legit", "Fraud"]))

    auc   = roc_auc_score(y_test, y_prob)
    ap    = average_precision_score(y_test, y_prob)
    f1    = f1_score(y_test, y_pred)
    print(f"AUC-ROC           : {auc:.4f}")
    print(f"Avg Precision (AP): {ap:.4f}")
    print(f"F1 Score          : {f1:.4f}")
    print(f"Decision threshold: {THRESHOLD}")

    _plot_confusion_matrix(y_test, y_pred)
    _plot_roc_curve(y_test, y_prob, auc)
    _plot_pr_curve(y_test, y_prob, ap)
    _plot_feature_importance(model, feature_names)

    return auc, ap, f1


def _plot_confusion_matrix(y_test, y_pred):
    cm = confusion_matrix(y_test, y_pred)
    plt.figure(figsize=(5, 4))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues",
                xticklabels=["Pred Legit", "Pred Fraud"],
                yticklabels=["Actual Legit", "Actual Fraud"])
    plt.title("Confusion Matrix")
    plt.tight_layout()
    plt.savefig("models/confusion_matrix.png", dpi=150)
    plt.close()
    print("Saved → models/confusion_matrix.png")


def _plot_roc_curve(y_test, y_prob, auc):
    fpr, tpr, _ = roc_curve(y_test, y_prob)
    plt.figure(figsize=(6, 5))
    plt.plot(fpr, tpr, lw=2, label=f"Random Forest (AUC = {auc:.3f})")
    plt.plot([0, 1], [0, 1], "k--", lw=1, label="Random baseline")
    plt.xlabel("False Positive Rate")
    plt.ylabel("True Positive Rate")
    plt.title("ROC Curve")
    plt.legend(loc="lower right")
    plt.tight_layout()
    plt.savefig("models/roc_curve.png", dpi=150)
    plt.close()
    print("Saved → models/roc_curve.png")


def _plot_pr_curve(y_test, y_prob, ap):
    prec, rec, _ = precision_recall_curve(y_test, y_prob)
    plt.figure(figsize=(6, 5))
    plt.plot(rec, prec, lw=2, label=f"AP = {ap:.3f}")
    plt.xlabel("Recall")
    plt.ylabel("Precision")
    plt.title("Precision-Recall Curve")
    plt.legend()
    plt.tight_layout()
    plt.savefig("models/pr_curve.png", dpi=150)
    plt.close()
    print("Saved → models/pr_curve.png")


def _plot_feature_importance(model, feature_names, top_n=15):
    importances = pd.Series(model.feature_importances_, index=feature_names) \
                    .sort_values(ascending=True).tail(top_n)
    plt.figure(figsize=(7, 5))
    importances.plot(kind="barh", color="#185FA5")
    plt.title(f"Top {top_n} Feature Importances")
    plt.xlabel("Importance")
    plt.tight_layout()
    plt.savefig("models/feature_importance.png", dpi=150)
    plt.close()
    print("Saved → models/feature_importance.png")


# ── 7. Main ──────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    os.makedirs("models", exist_ok=True)

    df                         = load_data()
    df                         = engineer_features(df)
    X_train, X_test, y_train, y_test, feat_names = split_data(df)
    X_train_res, X_test_sc, y_train_res, _       = preprocess(X_train, X_test, y_train)
    model                      = train_model(X_train_res, y_train_res)
    evaluate(model, X_test_sc, y_test, feat_names)

    print("\nDone! All outputs saved to models/")
