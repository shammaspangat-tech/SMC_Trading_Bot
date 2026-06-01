import argparse
import os

import numpy as np
import pandas as pd
from ta_replacement import ADXIndicator

from backtest import calculate_performance_metrics, load_csv


SESSION_WINDOWS = {
    "asia": (0, 7),
    "london": (7, 12),
    "new_york": (12, 17),
    "off_hours": (17, 24),
}


def add_common_features(df, atr_period=14, adx_period=14):
    out = df.copy().reset_index(drop=True)
    out["time"] = pd.to_datetime(out["time"])
    high = out["high"].astype(float)
    low = out["low"].astype(float)
    close = out["close"].astype(float)
    tr = pd.concat([
        high - low,
        (high - close.shift(1)).abs(),
        (low - close.shift(1)).abs(),
    ], axis=1).max(axis=1)
    out["atr"] = tr.rolling(atr_period, min_periods=1).mean()
    out["atr_median"] = out["atr"].rolling(200, min_periods=50).median()
    out["adx"] = ADXIndicator(high=high, low=low, close=close, window=adx_period).adx()
    out["hour"] = out["time"].dt.hour
    out["weekday"] = out["time"].dt.weekday
    return out


def in_session(hour, sessions):
    if not sessions:
        return True
    for session in sessions:
        start, end = SESSION_WINDOWS[session]
        if start <= hour < end:
            return True
    return False


def build_higher_timeframe(df, rule="1h", ema_period=200):
    htf = df.set_index("time").resample(rule).agg({
        "open": "first",
        "high": "max",
        "low": "min",
        "close": "last",
        "volume": "sum",
    }).dropna().reset_index()
    htf[f"ema_{ema_period}_{rule}"] = htf["close"].ewm(span=ema_period, adjust=False).mean()
    htf[f"slope_{ema_period}_{rule}"] = htf[f"ema_{ema_period}_{rule}"] - htf[f"ema_{ema_period}_{rule}"].shift(3)
    return htf[["time", f"ema_{ema_period}_{rule}", f"slope_{ema_period}_{rule}"]]


def attach_htf(df, rule="1h", ema_period=200):
    htf = build_higher_timeframe(df, rule=rule, ema_period=ema_period)
    return pd.merge_asof(
        df.sort_values("time"),
        htf.sort_values("time"),
        on="time",
        direction="backward",
    ).reset_index(drop=True)


def simulate_signals(df, signal_func, params, lookahead=50, spread=0.2, slippage=0.05,
                     commission=0.0, max_trades_per_day=2):
    prepared = signal_func.prepare(df, params)
    trades = []
    trades_per_day = {}
    start = int(params.get("warmup", 260))

    for i in range(start, len(prepared) - 1):
        row = prepared.iloc[i]
        if row["weekday"] >= 5:
            continue
        if not in_session(int(row["hour"]), params.get("sessions")):
            continue

        signal = signal_func(prepared, i, params)
        if signal is None:
            continue

        direction, sl, tp = signal
        trade_day = row["time"].date()
        trades_today = trades_per_day.get(trade_day, 0)
        if trades_today >= max_trades_per_day:
            continue
        trades_per_day[trade_day] = trades_today + 1

        entry = row["close"] + spread / 2 + slippage if direction == "BUY" else row["close"] - spread / 2 - slippage
        outcome = None
        for j in range(i + 1, min(i + 1 + lookahead, len(prepared))):
            high = prepared["high"].iloc[j]
            low = prepared["low"].iloc[j]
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
            last_close = prepared["close"].iloc[min(i + lookahead, len(prepared) - 1)]
            exit_price = last_close - spread / 2 - slippage if direction == "BUY" else last_close + spread / 2 + slippage
            pnl = exit_price - entry if direction == "BUY" else entry - exit_price
            outcome = ("UNRESOLVED", pnl - commission)

        trades.append({
            "i": i,
            "time": row["time"],
            "direction": direction,
            "entry": entry,
            "sl": sl,
            "tp": tp,
            "result": outcome[0],
            "pnl": outcome[1],
            "strategy": params.get("name", "strategy"),
        })

    return pd.DataFrame(trades)


def turtle_donchian_atr(df, i, params):
    row = df.iloc[i]
    if row["atr"] < row["atr_median"] * params["atr_regime_mult"]:
        return None
    if row["adx"] < params["adx_min"]:
        return None
    if row["close"] > row["donchian_high"]:
        sl = row["close"] - row["atr"] * params["sl_atr_mult"]
        tp = row["close"] + (row["close"] - sl) * params["tp_mult"]
        return "BUY", sl, tp
    if row["close"] < row["donchian_low"]:
        sl = row["close"] + row["atr"] * params["sl_atr_mult"]
        tp = row["close"] - (sl - row["close"]) * params["tp_mult"]
        return "SELL", sl, tp
    return None


def prepare_turtle(df, params):
    out = add_common_features(df, params["atr_period"], params["adx_period"])
    lookback = params["lookback"]
    out["donchian_high"] = out["high"].shift(1).rolling(lookback).max()
    out["donchian_low"] = out["low"].shift(1).rolling(lookback).min()
    return out


turtle_donchian_atr.prepare = prepare_turtle


def ema_mtf_pullback(df, i, params):
    row = df.iloc[i]
    prev = df.iloc[i - 1]
    htf_ema = row[f"ema_{params['htf_ema_period']}_{params['htf_rule']}"]
    htf_slope = row[f"slope_{params['htf_ema_period']}_{params['htf_rule']}"]
    if pd.isna(htf_ema) or pd.isna(htf_slope):
        return None
    if row["adx"] < params["adx_min"]:
        return None
    if row["close"] > htf_ema and htf_slope > 0 and row["ema_fast"] > row["ema_slow"]:
        if prev["low"] <= prev["ema_fast"] and row["close"] > row["ema_fast"]:
            sl = row["close"] - row["atr"] * params["sl_atr_mult"]
            tp = row["close"] + (row["close"] - sl) * params["tp_mult"]
            return "BUY", sl, tp
    if row["close"] < htf_ema and htf_slope < 0 and row["ema_fast"] < row["ema_slow"]:
        if prev["high"] >= prev["ema_fast"] and row["close"] < row["ema_fast"]:
            sl = row["close"] + row["atr"] * params["sl_atr_mult"]
            tp = row["close"] - (sl - row["close"]) * params["tp_mult"]
            return "SELL", sl, tp
    return None


def prepare_ema_mtf(df, params):
    out = add_common_features(df, params["atr_period"], params["adx_period"])
    out["ema_fast"] = out["close"].ewm(span=params["fast_ema"], adjust=False).mean()
    out["ema_slow"] = out["close"].ewm(span=params["slow_ema"], adjust=False).mean()
    out = attach_htf(out, rule=params["htf_rule"], ema_period=params["htf_ema_period"])
    return out


ema_mtf_pullback.prepare = prepare_ema_mtf


def volatility_session_breakout(df, i, params):
    row = df.iloc[i]
    if row["atr"] < row["atr_median"] * params["atr_regime_mult"]:
        return None
    if row["range_atr_mean"] < params["range_atr_min"]:
        return None
    if row["close"] > row["range_high"]:
        sl = row["close"] - row["atr"] * params["sl_atr_mult"]
        tp = row["close"] + (row["close"] - sl) * params["tp_mult"]
        return "BUY", sl, tp
    if row["close"] < row["range_low"]:
        sl = row["close"] + row["atr"] * params["sl_atr_mult"]
        tp = row["close"] - (sl - row["close"]) * params["tp_mult"]
        return "SELL", sl, tp
    return None


def prepare_vol_breakout(df, params):
    out = add_common_features(df, params["atr_period"], params["adx_period"])
    lookback = params["lookback"]
    out["range_high"] = out["high"].shift(1).rolling(lookback).max()
    out["range_low"] = out["low"].shift(1).rolling(lookback).min()
    out["range_atr_mean"] = ((out["high"] - out["low"]) / out["atr"].replace(0, np.nan)).rolling(lookback).mean()
    return out


volatility_session_breakout.prepare = prepare_vol_breakout


STRATEGIES = {
    "turtle_donchian_atr": (
        turtle_donchian_atr,
        {
            "name": "turtle_donchian_atr",
            "lookback": 55,
            "atr_period": 14,
            "adx_period": 14,
            "adx_min": 20,
            "atr_regime_mult": 0.8,
            "sl_atr_mult": 2.0,
            "tp_mult": 2.5,
            "sessions": None,
            "warmup": 300,
        },
    ),
    "ema_mtf_pullback": (
        ema_mtf_pullback,
        {
            "name": "ema_mtf_pullback",
            "fast_ema": 50,
            "slow_ema": 200,
            "htf_rule": "1h",
            "htf_ema_period": 200,
            "atr_period": 14,
            "adx_period": 14,
            "adx_min": 15,
            "sl_atr_mult": 1.5,
            "tp_mult": 2.0,
            "sessions": None,
            "warmup": 300,
        },
    ),
    "volatility_session_breakout": (
        volatility_session_breakout,
        {
            "name": "volatility_session_breakout",
            "lookback": 24,
            "atr_period": 14,
            "adx_period": 14,
            "atr_regime_mult": 1.1,
            "range_atr_min": 0.7,
            "sl_atr_mult": 1.5,
            "tp_mult": 2.0,
            "sessions": ["london", "new_york"],
            "warmup": 300,
        },
    ),
}


def summarize_trades(trades):
    if trades.empty:
        return {
            "trades": 0,
            "winrate": 0.0,
            "equity": 0.0,
            "expectancy": 0.0,
            "profit_factor": 0.0,
            "max_drawdown": 0.0,
            "recovery_factor": 0.0,
            "sharpe": 0.0,
        }
    metrics = calculate_performance_metrics(trades.to_dict("records"))
    wins = (trades["result"] == "WIN").sum()
    total = len(trades)
    equity = trades["pnl"].sum()
    return {
        "trades": total,
        "winrate": wins / total * 100 if total else 0.0,
        "equity": equity,
        "expectancy": metrics["expectancy"],
        "profit_factor": metrics["profit_factor"],
        "max_drawdown": metrics["max_drawdown"],
        "recovery_factor": metrics["recovery_factor"],
        "sharpe": metrics["sharpe"],
    }


def walk_forward_summary(df, signal_func, params, folds=5, spread=0.2, slippage=0.05):
    rows = []
    fold_size = len(df) // folds
    for fold in range(folds):
        start = fold * fold_size
        end = len(df) if fold == folds - 1 else (fold + 1) * fold_size
        fold_df = df.iloc[start:end].reset_index(drop=True)
        trades = simulate_signals(fold_df, signal_func, params, spread=spread, slippage=slippage)
        row = summarize_trades(trades)
        row["fold"] = fold + 1
        row["strategy"] = params["name"]
        rows.append(row)
    return pd.DataFrame(rows)


def main():
    parser = argparse.ArgumentParser(description="Compare stronger XAUUSD base strategies.")
    parser.add_argument("--file", default="data/xauusd_10y_5m.csv")
    parser.add_argument("--out-dir", default="strategy_results")
    parser.add_argument("--spread", type=float, default=0.2)
    parser.add_argument("--slippage", type=float, default=0.05)
    args = parser.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    df = load_csv(args.file)
    summary_rows = []
    wf_rows = []

    for name, (func, params) in STRATEGIES.items():
        trades = simulate_signals(df, func, params, spread=args.spread, slippage=args.slippage)
        trades.to_csv(os.path.join(args.out_dir, f"{name}_trades.csv"), index=False)
        row = summarize_trades(trades)
        row["strategy"] = name
        summary_rows.append(row)
        wf_rows.append(walk_forward_summary(df, func, params, spread=args.spread, slippage=args.slippage))

    summary = pd.DataFrame(summary_rows).sort_values(["profit_factor", "equity"], ascending=[False, False])
    walk_forward = pd.concat(wf_rows, ignore_index=True)
    summary.to_csv(os.path.join(args.out_dir, "strategy_summary.csv"), index=False)
    walk_forward.to_csv(os.path.join(args.out_dir, "strategy_walk_forward.csv"), index=False)

    print("Strategy comparison complete")
    print(summary.to_string(index=False))
    print("\nWalk-forward")
    print(walk_forward.to_string(index=False))
    print(f"\nFiles saved in: {args.out_dir}")


if __name__ == "__main__":
    main()
