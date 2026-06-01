import argparse
import itertools
import os

import numpy as np
import pandas as pd
from ta_replacement import ADXIndicator

from backtest import calculate_performance_metrics, load_csv


DEFAULT_PARAMS = {
    "short_ema": 50,
    "long_ema": 200,
    "atr_period": 14,
    "adx_period": 14,
    "adx_min": 0,
    "sl_atr_mult": 1.5,
    "tp_mult": 2.0,
    "atr_min": 0.5,
    "min_ema_separation_atr": 0,
    "min_slope_atr": 0,
    "allowed_sessions": None,
}


def add_indicators(df, params):
    out = df.copy()
    close = out["close"].astype(float)
    high = out["high"].astype(float)
    low = out["low"].astype(float)

    out["ema_short"] = close.ewm(span=params["short_ema"], adjust=False).mean()
    out["ema_long"] = close.ewm(span=params["long_ema"], adjust=False).mean()
    tr = pd.concat([
        high - low,
        (high - close.shift(1)).abs(),
        (low - close.shift(1)).abs(),
    ], axis=1).max(axis=1)
    out["atr"] = tr.rolling(window=params["atr_period"], min_periods=1).mean()
    adx = ADXIndicator(high=high, low=low, close=close, window=params["adx_period"])
    out["adx"] = adx.adx()
    out["ema_slope"] = out["ema_short"] - out["ema_short"].shift(3)
    out["ema_separation"] = (out["ema_short"] - out["ema_long"]).abs()
    return out


def simulate_simple(df, params=None, lookahead=50, warmup=210, spread=0.2,
                    slippage=0.05, commission=0.0, max_trades_per_day=2):
    params = {**DEFAULT_PARAMS, **(params or {})}
    df = add_indicators(df, params).reset_index(drop=True)
    trades = []
    trades_per_day = {}

    start = max(warmup, params["long_ema"], params["atr_period"]) + 2
    for i in range(start, len(df) - 1):
        row = df.iloc[i]
        prev = df.iloc[i - 1]
        if row["atr"] < params["atr_min"]:
            continue
        if row["adx"] < params["adx_min"]:
            continue
        if params["min_ema_separation_atr"] > 0 and row["ema_separation"] < row["atr"] * params["min_ema_separation_atr"]:
            continue
        if "time" in df.columns and params.get("allowed_sessions"):
            current_session = session_name(row["time"])
            if current_session not in params["allowed_sessions"]:
                continue

        direction = None
        buy_slope_ok = params["min_slope_atr"] <= 0 or row["ema_slope"] > row["atr"] * params["min_slope_atr"]
        sell_slope_ok = params["min_slope_atr"] <= 0 or row["ema_slope"] < -row["atr"] * params["min_slope_atr"]

        if (row["ema_short"] > row["ema_long"]
                and buy_slope_ok
                and prev["close"] <= prev["ema_short"]
                and row["close"] > row["ema_short"]):
            direction = "BUY"
            sl = row["close"] - row["atr"] * params["sl_atr_mult"]
            tp = row["close"] + (row["close"] - sl) * params["tp_mult"]
            entry = row["close"] + spread / 2 + slippage
        elif (row["ema_short"] < row["ema_long"]
              and sell_slope_ok
              and prev["close"] >= prev["ema_short"]
              and row["close"] < row["ema_short"]):
            direction = "SELL"
            sl = row["close"] + row["atr"] * params["sl_atr_mult"]
            tp = row["close"] - (sl - row["close"]) * params["tp_mult"]
            entry = row["close"] - spread / 2 - slippage
        else:
            continue

        trade_time = pd.to_datetime(row["time"]) if "time" in df.columns else None
        trade_day = trade_time.date() if trade_time is not None and not pd.isna(trade_time) else None
        if trade_day is not None:
            trades_today = trades_per_day.get(trade_day, 0)
            if trades_today >= max_trades_per_day:
                continue
            trades_per_day[trade_day] = trades_today + 1

        outcome = None
        for j in range(i + 1, min(i + 1 + lookahead, len(df))):
            high = df["high"].iloc[j]
            low = df["low"].iloc[j]
            if direction == "BUY":
                if low <= sl:
                    outcome = ("LOSS", sl - entry - commission)
                    break
                if high >= tp:
                    outcome = ("WIN", tp - entry - commission)
                    break
            else:
                if high >= sl:
                    outcome = ("LOSS", entry - sl - commission)
                    break
                if low <= tp:
                    outcome = ("WIN", entry - tp - commission)
                    break

        if outcome is None:
            last_close = df["close"].iloc[min(i + lookahead, len(df) - 1)]
            exit_price = last_close - spread / 2 - slippage if direction == "BUY" else last_close + spread / 2 + slippage
            pnl = exit_price - entry if direction == "BUY" else entry - exit_price
            outcome = ("UNRESOLVED", pnl - commission)

        trades.append({
            "i": i,
            "time": row["time"] if "time" in df.columns else None,
            "direction": direction,
            "entry": entry,
            "sl": sl,
            "tp": tp,
            "result": outcome[0],
            "pnl": outcome[1],
        })

    return summarize(trades)


def summarize(trades):
    metrics = calculate_performance_metrics(trades)
    total = len(trades)
    wins = sum(1 for t in trades if t["result"] == "WIN")
    losses = sum(1 for t in trades if t["result"] == "LOSS")
    unresolved = sum(1 for t in trades if t["result"] == "UNRESOLVED")
    equity = sum(t["pnl"] for t in trades)
    return {
        "trades": trades,
        "total": total,
        "wins": wins,
        "losses": losses,
        "unresolved": unresolved,
        "winrate": wins / total * 100 if total else 0.0,
        "equity": equity,
        "avg_pnl": equity / total if total else 0.0,
        "metrics": metrics,
    }


def compact_row(name, report, extra=None):
    metrics = report["metrics"]
    row = {
        "test": name,
        "trades": report["total"],
        "winrate": report["winrate"],
        "equity": report["equity"],
        "expectancy": metrics["expectancy"],
        "profit_factor": metrics["profit_factor"],
        "max_drawdown": metrics["max_drawdown"],
        "recovery_factor": metrics["recovery_factor"],
        "sharpe": metrics["sharpe"],
    }
    if extra:
        row.update(extra)
    return row


def param_grid():
    grid = {
        "short_ema": [40, 50],
        "long_ema": [200, 220],
        "atr_period": [14],
        "adx_period": [14],
        "adx_min": [0, 10, 20],
        "sl_atr_mult": [1.25, 1.5],
        "tp_mult": [2.0],
        "atr_min": [0.5],
        "min_ema_separation_atr": [0],
        "min_slope_atr": [0],
        "allowed_sessions": [None],
    }
    keys = list(grid)
    for values in itertools.product(*(grid[k] for k in keys)):
        yield dict(zip(keys, values))


def optimize_params(df, spread, slippage):
    rows = []
    for params in param_grid():
        report = simulate_simple(df, params=params, spread=spread, slippage=slippage)
        if report["total"] < 8:
            continue
        rows.append({**params, **compact_row("param", report)})
    if not rows:
        return DEFAULT_PARAMS.copy(), pd.DataFrame()
    results = pd.DataFrame(rows).sort_values(
        ["profit_factor", "expectancy", "trades"],
        ascending=[False, False, False],
    )
    best = {k: results.iloc[0][k] for k in DEFAULT_PARAMS}
    return best, results


def session_name(ts):
    hour = pd.to_datetime(ts).tz_convert("UTC").hour if pd.to_datetime(ts).tzinfo else pd.to_datetime(ts).hour
    if 7 <= hour < 12:
        return "London"
    if 12 <= hour < 17:
        return "New_York"
    if 0 <= hour < 7:
        return "Asia"
    return "Off_Hours"


def main():
    parser = argparse.ArgumentParser(description="Validate the Simple EMA+ATR strategy.")
    parser.add_argument("--file", default="xauusd_60d_5m.csv")
    parser.add_argument("--out-dir", default="validation_results")
    parser.add_argument("--spread", type=float, default=0.2)
    parser.add_argument("--slippage", type=float, default=0.05)
    args = parser.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    df = load_csv(args.file)
    split = int(len(df) * 0.70)
    train = df.iloc[:split].reset_index(drop=True)
    test = df.iloc[split:].reset_index(drop=True)

    rows = []
    default_full = simulate_simple(df, spread=args.spread, slippage=args.slippage)
    default_train = simulate_simple(train, spread=args.spread, slippage=args.slippage)
    default_oos = simulate_simple(test, spread=args.spread, slippage=args.slippage)
    rows.extend([
        compact_row("default_full", default_full),
        compact_row("default_train_70pct", default_train),
        compact_row("default_oos_30pct", default_oos),
    ])

    best_params, stability = optimize_params(train, args.spread, args.slippage)
    optimized_oos = simulate_simple(test, params=best_params, spread=args.spread, slippage=args.slippage)
    rows.append(compact_row("optimized_on_train_then_oos", optimized_oos, best_params))

    fold_rows = []
    fold_count = 3
    fold_size = len(df) // (fold_count + 1)
    for fold in range(fold_count):
        train_end = fold_size * (fold + 1)
        test_end = fold_size * (fold + 2)
        fold_train = df.iloc[:train_end].reset_index(drop=True)
        fold_test = df.iloc[train_end:test_end].reset_index(drop=True)
        best, _ = optimize_params(fold_train, args.spread, args.slippage)
        report = simulate_simple(fold_test, params=best, spread=args.spread, slippage=args.slippage)
        fold_rows.append(compact_row(f"walk_forward_fold_{fold + 1}", report, best))

    rows.extend(fold_rows)

    spread_rows = []
    for spread in [0.0, 0.1, 0.2, 0.3, 0.5, 0.8, 1.0]:
        report = simulate_simple(df, spread=spread, slippage=args.slippage)
        spread_rows.append(compact_row(f"spread_{spread}", report, {"spread": spread}))

    trade_df = pd.DataFrame(default_full["trades"])
    session_rows = []
    if not trade_df.empty and "time" in trade_df.columns:
        trade_df["time"] = pd.to_datetime(trade_df["time"])
        trade_df["session"] = trade_df["time"].apply(session_name)
        for name, group in trade_df.groupby("session"):
            report = summarize(group.to_dict("records"))
            session_rows.append(compact_row(f"session_{name}", report, {"session": name}))

    summary = pd.DataFrame(rows)
    summary.to_csv(os.path.join(args.out_dir, "validation_summary.csv"), index=False)
    pd.DataFrame(spread_rows).to_csv(os.path.join(args.out_dir, "spread_sensitivity.csv"), index=False)
    pd.DataFrame(session_rows).to_csv(os.path.join(args.out_dir, "session_analysis.csv"), index=False)
    stability.to_csv(os.path.join(args.out_dir, "parameter_stability_train_grid.csv"), index=False)

    trade_df = pd.DataFrame(default_full["trades"])
    if not trade_df.empty:
        trade_df["equity_curve"] = trade_df["pnl"].cumsum()
        trade_df.to_csv(os.path.join(args.out_dir, "default_equity_curve.csv"), index=False)

    print("Validation complete")
    print(summary.to_string(index=False))
    print("\nSpread sensitivity")
    print(pd.DataFrame(spread_rows).to_string(index=False))
    if session_rows:
        print("\nSession analysis")
        print(pd.DataFrame(session_rows).to_string(index=False))
    print(f"\nFiles saved in: {args.out_dir}")


if __name__ == "__main__":
    main()
