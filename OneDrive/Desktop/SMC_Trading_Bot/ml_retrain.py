"""
ml_retrain.py — Retrain XGBoost + LightGBM + GradientBoosting on full dataset
===============================================================================
Run this monthly on your machine to keep models fresh as Gold market shifts.

Usage:
    python ml_retrain.py --file data/xauusd_2004_2024_5m.csv --folds 8

Saves:
    models/xgboost_retrained.joblib
    models/lightgbm_retrained.joblib        (if lightgbm installed)
    models/gradient_boosting_retrained.joblib
    models/retrain_meta.json

Requires:
    pip install xgboost lightgbm scikit-learn pandas numpy joblib
"""
import argparse
import json
import os
import warnings
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
import joblib
from datetime import datetime
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.metrics import roc_auc_score

try:
    from xgboost import XGBClassifier
    HAS_XGB = True
except ImportError:
    HAS_XGB = False
    print("[WARN] pip install xgboost")

try:
    import lightgbm as lgb
    HAS_LGB = True
except ImportError:
    HAS_LGB = False
    print("[WARN] pip install lightgbm")

# ── Features ──────────────────────────────────────────────────────────────────
FEATURE_COLUMNS = [
    "atr", "adx", "ema_separation", "ema_slope",
    "distance_to_ema_short", "distance_to_ema_long",
    "candle_body_atr", "range_atr",
    "return_1", "return_3", "return_12",
    "hour", "weekday", "direction_num",
    "minute", "session_london", "session_ny", "atr_percentile_20d",
]

PARAMS = dict(short_ema=50, long_ema=200, atr_period=14, adx_period=14,
              adx_min=20, sl_atr_mult=1.25, tp_mult=2.0, atr_min=0.5)


def load_data(path):
    df = pd.read_csv(path)
    df.columns = [c.strip().lower() for c in df.columns]
    for col in ("date", "datetime", "timestamp"):
        if col in df.columns:
            df = df.rename(columns={col: "time"}); break
    df["time"] = pd.to_datetime(df["time"], errors="coerce")
    for c in ["open", "high", "low", "close", "volume"]:
        if c in df.columns:
            df[c] = pd.to_numeric(df[c], errors="coerce")
    df = df.dropna(subset=["open", "high", "low", "close"]).sort_values("time").reset_index(drop=True)
    print(f"[DATA] {len(df):,} bars | {df.time.iloc[0].date()} → {df.time.iloc[-1].date()}")
    return df


def build_features(df):
    out = df.copy()
    close = out["close"].astype(float)
    high  = out["high"].astype(float)
    low   = out["low"].astype(float)

    out["ema_short"] = close.ewm(span=PARAMS["short_ema"], adjust=False).mean()
    out["ema_long"]  = close.ewm(span=PARAMS["long_ema"],  adjust=False).mean()

    tr = pd.concat([high - low,
                    (high - close.shift()).abs(),
                    (low  - close.shift()).abs()], axis=1).max(1)
    out["atr"] = tr.rolling(PARAMS["atr_period"], min_periods=1).mean()

    # Wilder ADX
    try:
        import sys; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
        from ta_replacement import ADXIndicator
        out["adx"] = ADXIndicator(high=high, low=low, close=close, window=PARAMS["adx_period"]).adx()
    except Exception:
        pdm = (high.diff()).clip(lower=0); ndm = (-low.diff()).clip(lower=0)
        pdm[pdm < ndm] = 0; ndm[ndm < pdm] = 0
        atr14 = tr.ewm(alpha=1/14, adjust=False).mean()
        pdi = 100*(pdm.ewm(alpha=1/14,adjust=False).mean()/atr14.replace(0,np.nan))
        mdi = 100*(ndm.ewm(alpha=1/14,adjust=False).mean()/atr14.replace(0,np.nan))
        out["adx"] = (100*(pdi-mdi).abs()/(pdi+mdi).replace(0,np.nan)).ewm(alpha=1/14,adjust=False).mean()

    atr_safe = out["atr"].replace(0, np.nan)
    out["ema_slope"]             = out["ema_short"] - out["ema_short"].shift(3)
    out["ema_separation"]        = (out["ema_short"] - out["ema_long"]).abs()
    out["distance_to_ema_short"] = (close - out["ema_short"]) / atr_safe
    out["distance_to_ema_long"]  = (close - out["ema_long"])  / atr_safe
    out["candle_body_atr"]       = (out["close"] - out["open"]).abs() / atr_safe
    out["range_atr"]             = (high - low) / atr_safe
    out["return_1"]              = close.pct_change(1)
    out["return_3"]              = close.pct_change(3)
    out["return_12"]             = close.pct_change(12)
    out["hour"]                  = out["time"].dt.hour
    out["minute"]                = out["time"].dt.minute
    out["weekday"]               = out["time"].dt.dayofweek
    out["session_london"]        = out["hour"].apply(lambda h: 1 if 7  <= h < 12 else 0)
    out["session_ny"]            = out["hour"].apply(lambda h: 1 if 12 <= h < 17 else 0)
    out["atr_percentile_20d"]    = out["atr"].rolling(5760, min_periods=288).rank(pct=True)
    return out


def generate_trades(df, lookahead=50, spread=0.20, slip=0.05, max_day=2):
    df = build_features(df).reset_index(drop=True)
    rows = []; tpd = {}
    start = max(210, PARAMS["long_ema"]) + 5
    print(f"[TRADES] Scanning {len(df):,} bars…")

    for i in range(start, len(df) - lookahead - 1):
        r = df.iloc[i]; p = df.iloc[i-1]
        if r["weekday"] >= 5: continue
        if r["atr"] < PARAMS["atr_min"]: continue
        if r["adx"] < PARAMS["adx_min"]: continue
        if not (7 <= r["hour"] < 17): continue  # London + NY only

        # ATR regime filter
        atr_med = df["atr"].iloc[max(0,i-50):i].median()
        if r["atr"] < atr_med * 0.9: continue

        day = r["time"].date()
        if tpd.get(day, 0) >= max_day: continue

        buy  = r["ema_short"] > r["ema_long"] and p["close"] <= p["ema_short"] and r["close"] > r["ema_short"]
        sell = r["ema_short"] < r["ema_long"] and p["close"] >= p["ema_short"] and r["close"] < r["ema_short"]
        if not (buy or sell): continue

        direction = "BUY" if buy else "SELL"
        tpd[day] = tpd.get(day, 0) + 1

        entry = r["close"] + (spread/2 + slip) * (1 if buy else -1)
        sl = entry - r["atr"]*PARAMS["sl_atr_mult"] if buy else entry + r["atr"]*PARAMS["sl_atr_mult"]
        tp = entry + abs(entry-sl)*PARAMS["tp_mult"] if buy else entry - abs(entry-sl)*PARAMS["tp_mult"]

        outcome = None
        for j in range(i+1, min(i+1+lookahead, len(df))):
            h = df["high"].iloc[j]; l = df["low"].iloc[j]
            if buy:
                if l <= sl: outcome = ("LOSS", sl-entry); break
                if h >= tp: outcome = ("WIN",  tp-entry); break
            else:
                if h >= sl: outcome = ("LOSS", entry-sl); break
                if l <= tp: outcome = ("WIN",  entry-tp); break
        if outcome is None:
            lc = df["close"].iloc[min(i+lookahead, len(df)-1)]
            outcome = ("UNRESOLVED", (lc-entry) if buy else (entry-lc))

        trade = {"time": r["time"], "direction": direction, "direction_num": 1 if buy else -1,
                 "result": outcome[0], "pnl": outcome[1],
                 "label": 1 if outcome[0] == "WIN" else 0}
        for col in FEATURE_COLUMNS:
            trade[col] = float(r[col]) if col in r.index else 0.0
        rows.append(trade)

    T = pd.DataFrame(rows).replace([np.inf, -np.inf], np.nan).dropna(subset=FEATURE_COLUMNS + ["label"])
    print(f"[TRADES] {len(T):,} trades | Base WR: {T.label.mean():.1%}")
    return T


def _spw(df):
    pos = df["label"].sum(); neg = len(df) - pos
    return max(1.0, neg / max(1, pos))


def train_xgb(train):
    model = XGBClassifier(n_estimators=400, max_depth=4, learning_rate=0.02,
                          subsample=0.80, colsample_bytree=0.80, min_child_weight=10,
                          gamma=1.0, objective="binary:logistic", eval_metric="auc",
                          scale_pos_weight=_spw(train), random_state=42, n_jobs=-1, verbosity=0)
    model.fit(train[FEATURE_COLUMNS], train["label"])
    return model


def train_lgb(train):
    model = lgb.LGBMClassifier(n_estimators=400, max_depth=5, learning_rate=0.02,
                                subsample=0.80, colsample_bytree=0.80, min_child_samples=20,
                                reg_alpha=0.1, reg_lambda=1.0, scale_pos_weight=_spw(train),
                                objective="binary", metric="auc", random_state=42,
                                n_jobs=-1, verbose=-1)
    model.fit(train[FEATURE_COLUMNS], train["label"])
    return model


def train_gb(train):
    model = GradientBoostingClassifier(n_estimators=200, max_depth=3, learning_rate=0.05,
                                       subsample=0.80, random_state=42)
    model.fit(train[FEATURE_COLUMNS], train["label"])
    return model


def walk_forward(trades, folds=8):
    trades = trades.sort_values("time").reset_index(drop=True)
    fold_size = len(trades) // (folds + 1)
    results = []
    print(f"\n[WF] {folds}-fold walk-forward on {len(trades):,} trades")

    for fold in range(folds):
        train = trades.iloc[:fold_size*(fold+1)].copy()
        test  = trades.iloc[fold_size*(fold+1):fold_size*(fold+2)].copy()
        if train["label"].nunique() < 2 or len(test) < 10:
            continue

        baseline_wr = test["label"].mean()*100
        xgb_m = train_xgb(train) if HAS_XGB else None
        lgb_m  = train_lgb(train) if HAS_LGB else None
        gb_m   = train_gb(train)

        row = {"fold": fold+1, "train_size": len(train), "test_size": len(test), "baseline_wr": round(baseline_wr,1)}

        for name, model, thresh in [("xgb",xgb_m,0.65),("lgb",lgb_m,0.60),("gb",gb_m,0.55)]:
            if model is None: row[f"{name}_wr"]=0; row[f"{name}_trades"]=0; continue
            prob = model.predict_proba(test[FEATURE_COLUMNS])[:,1]
            filt = test.loc[prob >= thresh]
            row[f"{name}_wr"]     = round(filt["label"].mean()*100, 1) if len(filt) else 0
            row[f"{name}_trades"] = len(filt)
            row[f"{name}_equity"] = round(filt["pnl"].sum(), 2) if len(filt) else 0

        # Ensemble: XGB + LGB both approve
        if xgb_m and lgb_m:
            xp = xgb_m.predict_proba(test[FEATURE_COLUMNS])[:,1]
            lp = lgb_m.predict_proba(test[FEATURE_COLUMNS])[:,1]
            gp = gb_m.predict_proba(test[FEATURE_COLUMNS])[:,1]
            both = (xp >= 0.65) & (lp >= 0.60)
            one  = (xp >= 0.65) ^ (lp >= 0.60)
            ens  = both | (one & (gp >= 0.55))
            ef   = test.loc[ens]
            row["ensemble_wr"]     = round(ef["label"].mean()*100,1) if len(ef) else 0
            row["ensemble_trades"] = len(ef)
            row["ensemble_equity"] = round(ef["pnl"].sum(),2) if len(ef) else 0

        results.append(row)
        print(f"  Fold {fold+1}: base={baseline_wr:.1f}% | "
              f"XGB={row.get('xgb_wr',0):.1f}%({row.get('xgb_trades',0)}t) | "
              f"LGB={row.get('lgb_wr',0):.1f}%({row.get('lgb_trades',0)}t) | "
              f"Ens={row.get('ensemble_wr',0):.1f}%({row.get('ensemble_trades',0)}t)")

    return pd.DataFrame(results)


def save_models(trades, out_dir="models"):
    os.makedirs(out_dir, exist_ok=True)
    print(f"\n[SAVE] Training on all {len(trades):,} trades…")
    if HAS_XGB:
        m = train_xgb(trades)
        joblib.dump(m, os.path.join(out_dir, "xgboost_retrained.joblib"))
        print(f"  ✅ xgboost_retrained.joblib")
    if HAS_LGB:
        m = train_lgb(trades)
        joblib.dump(m, os.path.join(out_dir, "lightgbm_retrained.joblib"))
        print(f"  ✅ lightgbm_retrained.joblib")
    m = train_gb(trades)
    joblib.dump(m, os.path.join(out_dir, "gradient_boosting_retrained.joblib"))
    print(f"  ✅ gradient_boosting_retrained.joblib")
    meta = {"features": FEATURE_COLUMNS, "params": PARAMS,
            "trained": str(datetime.now().date()), "n_trades": len(trades)}
    with open(os.path.join(out_dir, "retrain_meta.json"), "w") as f:
        json.dump(meta, f, indent=2)
    print(f"  ✅ retrain_meta.json")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--file",    default="data/xauusd_2004_2024_5m.csv")
    p.add_argument("--folds",   type=int, default=8)
    p.add_argument("--lookahead", type=int, default=50)
    p.add_argument("--out-dir", default="models")
    args = p.parse_args()

    print("="*60)
    print("  ML Retrain — XGBoost + LightGBM + GradientBoosting")
    print(f"  File    : {args.file}")
    print(f"  Folds   : {args.folds}")
    print(f"  XGBoost : {'✅' if HAS_XGB else '❌  pip install xgboost'}")
    print(f"  LightGBM: {'✅' if HAS_LGB else '❌  pip install lightgbm'}")
    print("="*60)

    df     = load_data(args.file)
    trades = generate_trades(df, lookahead=args.lookahead)
    trades.to_csv("ml_retrain_trades.csv", index=False)

    wf = walk_forward(trades, folds=args.folds)
    wf.to_csv("ml_retrain_walk_forward.csv", index=False)

    print("\n" + "="*60)
    ens = wf["ensemble_wr"].mean() if "ensemble_wr" in wf.columns else 0
    xgb = wf["xgb_wr"].mean()     if "xgb_wr" in wf.columns else 0
    print(f"Avg XGB WR     : {xgb:.1f}%")
    print(f"Avg Ensemble WR: {ens:.1f}%")
    if ens >= 48:
        print("✅ Ensemble target reached (≥48%) — proceed to demo trading")
    elif ens >= 42:
        print("⚠️  Close to target — demo trade 1 month then reassess")
    else:
        print("❌ Below target — check ATR filter, try tighter ADX threshold")

    save_models(trades, out_dir=args.out_dir)
    print("\n✅ Done. Update config.yaml ml_filter.model_path if needed.")


if __name__ == "__main__":
    main()
