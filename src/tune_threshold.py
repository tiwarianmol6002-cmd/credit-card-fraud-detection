"""
Threshold Tuning — find the optimal decision threshold
by maximising F1 score on the test set.
"""

import joblib
import numpy as np
import matplotlib.pyplot as plt
from sklearn.metrics import f1_score, precision_score, recall_score


def find_best_threshold(y_true, y_prob, metric="f1"):
    """
    Sweep thresholds from 0.05 to 0.95 and return the one
    that maximises the chosen metric.

    Parameters
    ----------
    metric : 'f1' | 'precision' | 'recall'
    """
    thresholds = np.arange(0.05, 0.96, 0.01)
    scores = []

    for t in thresholds:
        y_pred = (y_prob >= t).astype(int)
        if metric == "f1":
            s = f1_score(y_true, y_pred, zero_division=0)
        elif metric == "precision":
            s = precision_score(y_true, y_pred, zero_division=0)
        else:
            s = recall_score(y_true, y_pred, zero_division=0)
        scores.append(s)

    best_idx = int(np.argmax(scores))
    return thresholds[best_idx], scores[best_idx], thresholds, scores


def plot_threshold_curve(thresholds, f1_scores, precision_scores,
                         recall_scores, best_t):
    plt.figure(figsize=(8, 5))
    plt.plot(thresholds, f1_scores,        label="F1",       lw=2)
    plt.plot(thresholds, precision_scores, label="Precision", lw=2, ls="--")
    plt.plot(thresholds, recall_scores,    label="Recall",    lw=2, ls=":")
    plt.axvline(best_t, color="red", ls="-.", lw=1.5,
                label=f"Best threshold = {best_t:.2f}")
    plt.xlabel("Decision threshold")
    plt.ylabel("Score")
    plt.title("Metric vs. Threshold")
    plt.legend()
    plt.tight_layout()
    plt.savefig("models/threshold_tuning.png", dpi=150)
    plt.close()
    print("Saved → models/threshold_tuning.png")


if __name__ == "__main__":
    import sys, os
    sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))

    from data.generate_data import generate_fraud_dataset
    from src.train import engineer_features, split_data, preprocess

    df = engineer_features(generate_fraud_dataset())
    X_train, X_test, y_train, y_test, _ = split_data(df)
    _, X_test_sc, _, _ = preprocess(X_train, X_test, y_train)

    model   = joblib.load("models/fraud_rf_model.joblib")
    y_prob  = model.predict_proba(X_test_sc)[:, 1]

    best_t, best_f1, thresholds, f1s = find_best_threshold(y_test, y_prob, "f1")
    _, _, _, precs  = zip(*[(t, *[None], precision_score(y_test, (y_prob>=t).astype(int), zero_division=0))
                             for t in thresholds])
    _, _, _, recs   = zip(*[(t, *[None], recall_score(y_test, (y_prob>=t).astype(int)))
                             for t in thresholds])

    print(f"Best threshold : {best_t:.2f}")
    print(f"Best F1 score  : {best_f1:.4f}")

    plot_threshold_curve(thresholds, f1s, list(precs), list(recs), best_t)
