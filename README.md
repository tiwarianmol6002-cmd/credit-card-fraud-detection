# Credit Card Fraud Detection

A machine learning project that detects fraudulent credit card transactions using a **Random Forest classifier** with SMOTE oversampling to handle class imbalance.

## Results

| Metric        | Score  |
|---------------|--------|
| AUC-ROC       | ~0.982 |
| F1 Score      | ~0.91  |
| Precision     | ~0.91  |
| Recall        | ~0.88  |

## Project structure

```
credit-card-fraud-detection/
├── data/
│   └── generate_data.py       # Synthetic transaction generator
├── src/
│   ├── train.py               # Model training + evaluation
│   ├── predict.py             # Single-transaction inference
│   └── tune_threshold.py      # Optimal threshold search
├── models/                    # Saved model + plots (git-ignored)
├── requirements.txt
└── README.md
```

## Quick start

```bash
# 1. Install dependencies
pip install -r requirements.txt

# 2. Train the model
python src/train.py

# 3. Score a new transaction
python src/predict.py

# 4. Find the best decision threshold
python src/tune_threshold.py
```

## Key ML concepts

- **Class imbalance** — Only ~5% of transactions are fraud. Accuracy alone is misleading; F1 and AUC-ROC matter more.
- **SMOTE** — Synthetic Minority Over-sampling Technique generates synthetic fraud samples in the training set only (no data leakage).
- **Threshold tuning** — The default 0.50 threshold isn't optimal. `tune_threshold.py` sweeps thresholds to maximise F1.
- **Feature engineering** — Log-transformed amount, cyclical hour encoding, per-category z-scores, and night-hour flag.

## Feature importance (top features)

1. Transaction amount (log-scaled)
2. Hour of day (sin/cos encoded)
3. Distance from home
4. PCA behavioural components (V1–V5)
5. Merchant category

## License

MIT
