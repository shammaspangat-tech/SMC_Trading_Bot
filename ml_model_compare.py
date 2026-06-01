import argparse
import os

import numpy as np
import pandas as pd
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.metrics import accuracy_score, precision_score, recall_score
from xgboost import XGBClassifier

from ml_trade_filter import FEATURE_COLUMNS, generate_signal_trades, row_summary
from backtest import load_csv
from validate_simple_strategy import DEFAULT_PARAMS


def make_model(name, train):
    if name == "random_forest":
        return RandomForestClassifier(
            n_estimators=300,
            max_depth=5,
            min_samples_leaf=20,
            class_weight="balanced",
            random_state=42,
            n_jobs=2,
        )
    if name == "gradient_boosting":
        return GradientBoostingClassifier(
            n_estimators=200,
            learning_rate=0.03,
            max_depth=3,
            subsample=0.85,
            random_state=42,
        )
    if name == "xgboost":
        positive = max(1, int(train["label"].sum()))
        negative = max(1, len(train) - positive)
        return XGBClassifier(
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
    raise ValueError(f"Unknown model: {name}")


def walk_forward_model(trades, model_name, threshold, folds=5):
    rows = []
    filtered_parts = []
    trades = trades.sort_values("time").reset_index(drop=True)
    fold_size = len(trades) // (folds + 1)
    if fold_size < 20:
        return pd.DataFrame(), pd.DataFrame()

    for fold in range(folds):
        train_end = fold_size * (fold + 1)
        test_end = fold_size * (fold + 2)
        train = trades.iloc[:train_end].copy()
        test = trades.iloc[train_end:test_end].copy()
        if train.empty or test.empty or train["label"].nunique() < 2:
            continue

        model = make_model(model_name, train)
        model.fit(train[FEATURE_COLUMNS], train["label"])
        prob = model.predict_proba(test[FEATURE_COLUMNS])[:, 1]
        pred = (prob >= threshold).astype(int)

        filtered = test.loc[prob >= threshold].copy()
        filtered["ml_probability"] = prob[prob >= threshold]
        filtered["model"] = model_name
        filtered["threshold"] = threshold
        filtered_parts.append(filtered)

        common_metrics = {
            "model": model_name,
            "threshold": threshold,
            "fold": fold + 1,
            "accuracy": accuracy_score(test["label"], pred),
            "precision": precision_score(test["label"], pred, zero_division=0),
            "recall": recall_score(test["label"], pred, zero_division=0),
        }
        rows.append({
            **row_summary(f"{model_name}_fold_{fold + 1}_baseline", test),
            **common_metrics,
            "mode": "baseline",
        })
        rows.append({
            **row_summary(f"{model_name}_fold_{fold + 1}_hybrid_filtered", filtered),
            **common_metrics,
            "mode": "hybrid_filtered",
        })

    filtered_all = pd.concat(filtered_parts, ignore_index=True) if filtered_parts else pd.DataFrame()
    return pd.DataFrame(rows), filtered_all


def max_drawdown_percent(filtered, account_size=50000.0, risk_percent=0.005):
    if filtered.empty:
        return 0.0
    risk_dollars = account_size * risk_percent
    risk_units = (filtered["entry"] - filtered["sl"]).abs().replace(0, np.nan)
    pnl_dollars = filtered["pnl"] / risk_units * risk_dollars
    equity = pnl_dollars.fillna(0).cumsum()
    peak = np.maximum.accumulate(np.insert(equity.values, 0, 0.0))[1:]
    dd = (peak - equity.values).max() if len(equity) else 0.0
    return dd / account_size * 100


def main():
    parser = argparse.ArgumentParser(description="Compare supervised ML models for hybrid trade filtering.")
    parser.add_argument("--dataset", default="ml_results/ml_trade_dataset.csv")
    parser.add_argument("--source-file", default="data/xauusd_10y_5m.csv")
    parser.add_argument("--out-dir", default="ml_model_results")
    parser.add_argument("--account-size", type=float, default=50000.0)
    parser.add_argument("--risk-percent", type=float, default=0.005)
    args = parser.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    if os.path.exists(args.dataset):
        trades = pd.read_csv(args.dataset, parse_dates=["time"])
    else:
        df = load_csv(args.source_file)
        trades = generate_signal_trades(df, DEFAULT_PARAMS.copy())
        trades.to_csv(args.dataset, index=False)

    model_names = ["random_forest", "gradient_boosting", "xgboost"]
    thresholds = [0.55, 0.60, 0.65, 0.70, 0.75]
    summary_rows = []
    wf_rows = []

    for model_name in model_names:
        for threshold in thresholds:
            wf, filtered = walk_forward_model(trades, model_name, threshold)
            if not wf.empty:
                wf_rows.append(wf)
            row = row_summary(f"{model_name}_threshold_{threshold}", filtered)
            row["model"] = model_name
            row["threshold"] = threshold
            row["funded_dd_percent"] = max_drawdown_percent(
                filtered,
                account_size=args.account_size,
                risk_percent=args.risk_percent,
            )
            summary_rows.append(row)
            if not filtered.empty:
                filtered.to_csv(
                    os.path.join(args.out_dir, f"{model_name}_threshold_{str(threshold).replace('.', '_')}_trades.csv"),
                    index=False,
                )

    summary = pd.DataFrame(summary_rows).sort_values(
        ["profit_factor", "winrate", "trades"],
        ascending=[False, False, False],
    )
    walk_forward = pd.concat(wf_rows, ignore_index=True) if wf_rows else pd.DataFrame()

    summary.to_csv(os.path.join(args.out_dir, "model_threshold_summary.csv"), index=False)
    walk_forward.to_csv(os.path.join(args.out_dir, "model_walk_forward.csv"), index=False)

    print("Supervised hybrid ML comparison complete")
    print(summary.to_string(index=False))
    print(f"\nFiles saved in: {args.out_dir}")


if __name__ == "__main__":
    main()
