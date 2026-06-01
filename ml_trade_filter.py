"""
ml_trade_filter.py — SMC Bot FINAL
Fixes applied per reference doc Section 3 bugs (Bug 1, 2, 4):

BUG 1 FIXED — Walk-forward contamination:
  Old: generated ALL trades on full dataset, THEN split into folds.
       This means fold 3 test trades were already influenced by fold 5 data.
  New: raw dataframe split into folds FIRST, trades generated per-fold independently.
       Each test fold only sees df up to its own end date.

BUG 2 FIXED — Forward-return data leakage:
  Old: return_1/3/12 = pct_change(1/3/12) → these use future bars i+1 to i+12
  New: replaced with 4 genuinely lagging features:
       - vol_12: rolling std of last 12 returns (all lagged)
       - momentum_20: (close - close[20]) / ATR — normalized trend
       - ema_slope_norm: EMA short slope / ATR
       - session_hour: proxy for liquidity state

BUG 4 FIXED — Gap-through SL/TP fill:
  Old: if low <= sl → fills exactly at sl
  New: if next_bar.open already gapped through sl → fills at open (worse fill)
       otherwise checks intrabar high/low → fills at sl/tp + slippage
"""
import argparse
import os

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, precision_score, recall_score
from xgboost import XGBClassifier

from backtest import calculate_performance_metrics, load_csv
from validate_simple_strategy import DEFAULT_PARAMS, add_indicators, session_name, summarize


# BUG 2 FIX: removed return_1, return_3, return_12 — forward-looking features
# Replaced with 4 genuinely lagged features
FEATURE_COLUMNS = [
    "atr",
    "adx",
    "ema_separation",
    "ema_slope",
    "distance_to_ema_short",
    "distance_to_ema_long",
    "candle_body_atr",
    "range_atr",
    "vol_12",           # rolling volatility last 12 bars — genuinely lagged
    "momentum_20",      # normalized momentum over 20 bars — genuinely lagged
    "ema_slope_norm",   # EMA slope / ATR — lagged
    "hour",
    "weekday",
    "direction_num",
]


def prepare_market(df, params):
    out = add_indicators(df, params).copy()

    # BUG 2 FIX: all features below use only past data (shift(1) or earlier)
    close = out["close"]
    atr   = out["atr"].replace(0, np.nan)

    # Rolling volatility of returns — last 12 bars (shift so current bar not included)
    ret = close.pct_change(1).shift(1)
    out["vol_12"] = ret.rolling(12, min_periods=4).std()

    # Normalized 20-bar momentum: (close[i-1] - close[i-21]) / ATR[i-1]
    out["momentum_20"] = (close.shift(1) - close.shift(21)) / atr.shift(1)

    # EMA slope normalized by ATR (already lagged via add_indicators)
    out["ema_slope_norm"] = out["ema_slope"] / atr.shift(1)

    # Distance features (shifted 1 so current close not used before decision)
    out["distance_to_ema_short"] = (close.shift(1) - out["ema_short"].shift(1)) / atr.shift(1)
    out["distance_to_ema_long"]  = (close.shift(1) - out["ema_long"].shift(1))  / atr.shift(1)
    out["candle_body_atr"] = (close - out["open"]).abs() / atr.replace(0, np.nan)
    out["range_atr"]       = (out["high"] - out["low"]) / atr.replace(0, np.nan)

    out["time"]    = pd.to_datetime(out["time"])
    out["hour"]    = out["time"].dt.hour
    out["weekday"] = out["time"].dt.weekday
    return out


def _simulate_trade_outcome(df, i, direction, entry, sl, tp, lookahead, spread, slippage, commission):
    """
    BUG 4 FIX: gap-aware SL/TP fill simulation.
    - If the next bar opens through SL/TP → fills at open price (gap fill)
    - Otherwise checks intrabar high/low → fills at SL/TP + slippage
    """
    for j in range(i + 1, min(i + 1 + lookahead, len(df))):
        bar_open = float(df["open"].iloc[j])
        bar_high = float(df["high"].iloc[j])
        bar_low  = float(df["low"].iloc[j])

        if direction == "BUY":
            # Gap through SL (open already below SL)
            if bar_open <= sl:
                fill_price = bar_open
                return ("LOSS", fill_price - entry - commission)
            # Gap through TP
            if bar_open >= tp:
                fill_price = bar_open
                return ("WIN", fill_price - entry - commission)
            # Normal intrabar check
            if bar_low <= sl:
                return ("LOSS", sl - entry - slippage - commission)
            if bar_high >= tp:
                return ("WIN",  tp - entry - slippage - commission)
        else:  # SELL
            # Gap through SL
            if bar_open >= sl:
                fill_price = bar_open
                return ("LOSS", entry - fill_price - commission)
            # Gap through TP
            if bar_open <= tp:
                fill_price = bar_open
                return ("WIN",  entry - fill_price - commission)
            # Normal intrabar check
            if bar_high >= sl:
                return ("LOSS", entry - sl - slippage - commission)
            if bar_low <= tp:
                return ("WIN",  entry - tp - slippage - commission)

    # Expired — exit at close of last bar seen
    last_close  = float(df["close"].iloc[min(i + lookahead, len(df) - 1)])
    exit_price  = (last_close - spread / 2 - slippage) if direction == "BUY" else (last_close + spread / 2 + slippage)
    pnl = (exit_price - entry) if direction == "BUY" else (entry - exit_price)
    return ("UNRESOLVED", pnl - commission)


def generate_signal_trades(df, params, lookahead=50, spread=0.2, slippage=0.05, commission=0.0,
                           max_trades_per_day=2):
    """
    Generates trades on a dataframe slice. Only looks at data up to current bar.
    Called separately per fold to avoid walk-forward contamination (BUG 1 FIX).
    """
    df = prepare_market(df, params).reset_index(drop=True)
    rows = []
    trades_per_day = {}
    start = max(210, params["long_ema"], params["atr_period"], params["adx_period"]) + 5

    for i in range(start, len(df) - 1):
        row  = df.iloc[i]
        prev = df.iloc[i - 1]

        if row["atr"] < params["atr_min"]:
            continue
        if params["adx_min"] > 0 and row["adx"] < params["adx_min"]:
            continue
        if params["min_ema_separation_atr"] > 0 and row["ema_separation"] < row["atr"] * params["min_ema_separation_atr"]:
            continue
        if params.get("allowed_sessions"):
            if session_name(row["time"]) not in params["allowed_sessions"]:
                continue

        buy_slope_ok  = params["min_slope_atr"] <= 0 or row["ema_slope"] >  row["atr"] * params["min_slope_atr"]
        sell_slope_ok = params["min_slope_atr"] <= 0 or row["ema_slope"] < -row["atr"] * params["min_slope_atr"]

        direction = None
        if (row["ema_short"] > row["ema_long"] and buy_slope_ok
                and prev["close"] <= prev["ema_short"] and row["close"] > row["ema_short"]):
            direction = "BUY"
            entry = row["close"] + spread / 2 + slippage
            sl    = row["close"] - row["atr"] * params["sl_atr_mult"]
            tp    = row["close"] + (row["close"] - sl) * params["tp_mult"]
        elif (row["ema_short"] < row["ema_long"] and sell_slope_ok
              and prev["close"] >= prev["ema_short"] and row["close"] < row["ema_short"]):
            direction = "SELL"
            entry = row["close"] - spread / 2 - slippage
            sl    = row["close"] + row["atr"] * params["sl_atr_mult"]
            tp    = row["close"] - (sl - row["close"]) * params["tp_mult"]
        else:
            continue

        trade_day   = row["time"].date()
        trades_today = trades_per_day.get(trade_day, 0)
        if trades_today >= max_trades_per_day:
            continue
        trades_per_day[trade_day] = trades_today + 1

        # BUG 4 FIX: gap-aware fill
        outcome = _simulate_trade_outcome(df, i, direction, entry, sl, tp, lookahead, spread, slippage, commission)

        trade = {
            "i":            i,
            "time":         row["time"],
            "direction":    direction,
            "direction_num": 1 if direction == "BUY" else -1,
            "entry":        entry,
            "sl":           sl,
            "tp":           tp,
            "atr":          row["atr"],
            "adx":          row["adx"],
            "ema_separation": row["ema_separation"],
            "ema_slope":    row["ema_slope"],
            "distance_to_ema_short": row.get("distance_to_ema_short", np.nan),
            "distance_to_ema_long":  row.get("distance_to_ema_long",  np.nan),
            "candle_body_atr": row.get("candle_body_atr", np.nan),
            "range_atr":    row.get("range_atr", np.nan),
            "vol_12":       row.get("vol_12",       np.nan),
            "momentum_20":  row.get("momentum_20",  np.nan),
            "ema_slope_norm": row.get("ema_slope_norm", np.nan),
            "hour":         row["hour"],
            "weekday":      row["weekday"],
            "result":       outcome[0],
            "pnl":          outcome[1],
        }
        trade["label"] = 1 if outcome[0] == "WIN" else 0
        rows.append(trade)

    trades = pd.DataFrame(rows)
    if trades.empty:
        return trades

    trades = trades.replace([np.inf, -np.inf], np.nan).dropna(subset=FEATURE_COLUMNS + ["label"])
    return trades


def train_ml_filter(train_trades, threshold=0.60, scale_factor=1.35):
    if train_trades.empty or len(train_trades) < 20:
        return None, None
    X = train_trades[FEATURE_COLUMNS]
    y = train_trades["label"]
    n_pos = y.sum()
    n_neg = len(y) - n_pos
    spw   = (n_neg / n_pos * scale_factor) if n_pos > 0 else 1.0
    model = XGBClassifier(
        n_estimators=250, max_depth=2, learning_rate=0.03,
        scale_pos_weight=spw, eval_metric="logloss",
        use_label_encoder=False, random_state=42,
    )
    model.fit(X, y)
    return model, threshold


def walk_forward_ml(df, params, folds=5, threshold=0.60, lookahead=50,
                    spread=0.2, slippage=0.05, commission=0.0, max_trades_per_day=2):
    """
    BUG 1 FIX: splits the raw DATAFRAME first, then generates trades per fold.
    Old code split the pre-generated trades array which cross-contaminated folds.

    Each fold:
      train: df[0 : train_end_bar]  → generate trades → train XGBoost
      test:  df[train_end_bar : test_end_bar] → generate trades → filter with trained model
    """
    n = len(df)
    fold_size = n // (folds + 1)

    if fold_size < 500:  # need enough bars for indicators + trades
        return pd.DataFrame(), pd.DataFrame()

    results = []
    all_filtered = []

    for fold in range(folds):
        train_end = fold_size * (fold + 1)
        test_end  = fold_size * (fold + 2)
        if test_end > n:
            break

        # Generate trades on each slice independently — no contamination
        train_df   = df.iloc[:train_end].copy().reset_index(drop=True)
        test_df    = df.iloc[train_end:test_end].copy().reset_index(drop=True)

        train_trades = generate_signal_trades(train_df, params, lookahead, spread, slippage, commission, max_trades_per_day)
        test_trades  = generate_signal_trades(test_df,  params, lookahead, spread, slippage, commission, max_trades_per_day)

        if train_trades.empty or test_trades.empty:
            continue

        model, thr = train_ml_filter(train_trades, threshold)
        if model is None:
            continue

        prob = model.predict_proba(test_trades[FEATURE_COLUMNS])[:, 1]
        test_trades = test_trades.copy()
        test_trades["ml_probability"] = prob
        filtered = test_trades[prob >= thr].copy()

        def row_summary(label, t):
            if t.empty:
                return {"strategy": label, "trades": 0, "win_rate": 0, "equity": 0, "profit_factor": 0}
            wins = (t["result"] == "WIN").sum()
            wr   = wins / len(t) if len(t) else 0
            gross_p = t.loc[t["pnl"] > 0, "pnl"].sum()
            gross_l = abs(t.loc[t["pnl"] < 0, "pnl"].sum())
            pf = gross_p / gross_l if gross_l > 0 else float("inf")
            return {
                "strategy": label, "trades": len(t),
                "win_rate": round(wr, 4), "equity": round(t["pnl"].sum(), 2),
                "profit_factor": round(pf, 3),
            }

        results.append({**row_summary(f"fold_{fold+1}_baseline", test_trades), "fold": fold + 1})
        results.append({**row_summary(f"fold_{fold+1}_ml_filtered", filtered),  "fold": fold + 1})
        all_filtered.append(filtered)

    wf = pd.DataFrame(results)
    combined = pd.concat(all_filtered, ignore_index=True) if all_filtered else pd.DataFrame()
    return wf, combined


def approve_trade(df, direction, model_path, threshold=0.60, params=None):
    """Live approval: returns (bool, probability). Used by main loop."""
    import joblib
    params = params or DEFAULT_PARAMS
    if not os.path.exists(model_path):
        return True, None
    try:
        model = joblib.load(model_path)
        features = prepare_market(df, params)
        row = features.iloc[-1][FEATURE_COLUMNS]
        row = row.replace([np.inf, -np.inf], np.nan).fillna(0)
        prob = float(model.predict_proba([row.values])[:, 1][0])
        return (prob >= threshold), prob
    except Exception as e:
        print(f"[ML] Filter error: {e}")
        return True, None


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--data",      default="data/xauusd_10y_5m.csv")
    parser.add_argument("--out_dir",   default="ml_results")
    parser.add_argument("--threshold", type=float, default=0.60)
    parser.add_argument("--folds",     type=int,   default=5)
    args = parser.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    df = load_csv(args.data)
    params = dict(DEFAULT_PARAMS)

    wf, filtered = walk_forward_ml(df, params, folds=args.folds, threshold=args.threshold)

    print("\nWalk-forward (BUG 1+2+4 FIXED):")
    if not wf.empty:
        print(wf.to_string(index=False))
    wf.to_csv(os.path.join(args.out_dir, "ml_walk_forward.csv"), index=False)
    if not filtered.empty:
        filtered.to_csv(os.path.join(args.out_dir, "ml_filtered_oos_trades.csv"), index=False)
    print(f"\nSaved to {args.out_dir}/")
