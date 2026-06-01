import argparse
import json
import os

import joblib
import pandas as pd
from xgboost import XGBClassifier

from ml_trade_filter import FEATURE_COLUMNS


def train_xgboost(trades):
    positive = max(1, int(trades["label"].sum()))
    negative = max(1, len(trades) - positive)
    model = XGBClassifier(
        n_estimators=250,
        max_depth=3,
        learning_rate=0.03,
        subsample=0.85,
        colsample_bytree=0.85,
        objective="binary:logistic",
        eval_metric="logloss",
        scale_pos_weight=negative / positive,
        random_state=42,
        n_jobs=2,
    )
    model.fit(trades[FEATURE_COLUMNS], trades["label"])
    return model


def main():
    parser = argparse.ArgumentParser(description="Train the live XGBoost trade-quality filter artifact.")
    parser.add_argument("--dataset", default="ml_results/ml_trade_dataset.csv")
    parser.add_argument("--model-out", default="models/xgboost_trade_filter.joblib")
    parser.add_argument("--threshold", type=float, default=0.70)
    args = parser.parse_args()

    trades = pd.read_csv(args.dataset)
    os.makedirs(os.path.dirname(args.model_out), exist_ok=True)
    model = train_xgboost(trades)
    joblib.dump(model, args.model_out)

    metadata = {
        "model": "xgboost",
        "threshold": args.threshold,
        "features": FEATURE_COLUMNS,
        "training_rows": int(len(trades)),
        "positive_rate": float(trades["label"].mean()),
    }
    with open(args.model_out + ".json", "w", encoding="utf-8") as handle:
        json.dump(metadata, handle, indent=2)

    print(f"Saved model: {args.model_out}")
    print(metadata)


if __name__ == "__main__":
    main()
