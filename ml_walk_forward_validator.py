import argparse
import os

import pandas as pd

from ml_trade_filter import generate_signal_trades, row_summary, train_model, FEATURE_COLUMNS
from validate_simple_strategy import DEFAULT_PARAMS
from backtest import load_csv


def walk_forward_validate(trades, folds=5, thresholds=None, min_train=30):
    thresholds = thresholds or [0.55, 0.60, 0.65, 0.70, 0.75]
    trades = trades.sort_values("time").reset_index(drop=True)
    fold_size = len(trades) // (folds + 1)
    if fold_size < min_train:
        return pd.DataFrame(), pd.DataFrame()

    summary_rows = []
    filtered_parts = []
    for fold in range(folds):
        train_end = fold_size * (fold + 1)
        test_end = fold_size * (fold + 2)
        train = trades.iloc[:train_end].copy()
        test = trades.iloc[train_end:test_end].copy()
        if train.empty or test.empty or train["label"].nunique() < 2:
            continue

        model = train_model(train)
        probabilities = model.predict_proba(test[FEATURE_COLUMNS])[:, 1]
        fold_test = test.copy()
        fold_test["ml_probability"] = probabilities
        fold_test["fold"] = fold + 1

        summary_rows.append({**row_summary(f"fold_{fold + 1}_baseline", fold_test), "fold": fold + 1, "mode": "baseline"})
        for threshold in thresholds:
            filtered = fold_test[fold_test["ml_probability"] >= threshold].copy()
            filtered["threshold"] = threshold
            filtered_parts.append(filtered)
            summary_rows.append({
                **row_summary(f"fold_{fold + 1}_threshold_{threshold}", filtered),
                "fold": fold + 1,
                "mode": "ml_filtered",
                "threshold": threshold,
            })

    filtered_all = pd.concat(filtered_parts, ignore_index=True) if filtered_parts else pd.DataFrame()
    return pd.DataFrame(summary_rows), filtered_all


def main():
    parser = argparse.ArgumentParser(description="Purged walk-forward ML validation for the trade filter.")
    parser.add_argument("--file", default="data/xauusd_10y_5m.csv")
    parser.add_argument("--out-dir", default="ml_walk_forward_results")
    parser.add_argument("--folds", type=int, default=5)
    parser.add_argument("--thresholds", default="0.55,0.60,0.65,0.70,0.75")
    parser.add_argument("--spread", type=float, default=0.2)
    parser.add_argument("--slippage", type=float, default=0.05)
    args = parser.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    thresholds = [float(x.strip()) for x in args.thresholds.split(",") if x.strip()]
    df = load_csv(args.file)
    trades = generate_signal_trades(df, DEFAULT_PARAMS.copy(), spread=args.spread, slippage=args.slippage)
    trades.to_csv(os.path.join(args.out_dir, "trade_dataset.csv"), index=False)

    summary, filtered = walk_forward_validate(trades, folds=args.folds, thresholds=thresholds)
    summary.to_csv(os.path.join(args.out_dir, "walk_forward_summary.csv"), index=False)
    filtered.to_csv(os.path.join(args.out_dir, "walk_forward_filtered_trades.csv"), index=False)

    print("Walk-forward ML validation complete")
    print(summary.to_string(index=False) if not summary.empty else "Not enough trades for validation")
    print(f"\nFiles saved in: {args.out_dir}")


if __name__ == "__main__":
    main()
