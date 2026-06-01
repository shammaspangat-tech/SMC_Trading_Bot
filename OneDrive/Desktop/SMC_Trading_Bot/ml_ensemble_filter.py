"""
ml_ensemble_filter.py — Dual-model ensemble (XGBoost + LightGBM)
=================================================================
Only trade when BOTH models approve. If only one approves, use a
third model (GradientBoosting) as tiebreaker.

Expected improvement: WR 35% → 44-48% by eliminating weak signals.

Usage (in main.py):
    from ml_ensemble_filter import EnsembleFilter
    ensemble = EnsembleFilter(config)
    allowed, probs = ensemble.approve(df, direction)

Install:
    pip install lightgbm xgboost scikit-learn joblib
"""
import os
import numpy as np
import pandas as pd
import joblib

from ml_trade_filter import FEATURE_COLUMNS, prepare_market
from validate_simple_strategy import DEFAULT_PARAMS

_MODEL_CACHE = {}

# Thresholds — tuned from walk-forward fold 1 results
XGB_THRESHOLD = 0.65   # XGBoost: fold1 WR 50% @ 0.70, use 0.65 for more trades
LGB_THRESHOLD = 0.60   # LightGBM: slightly lower threshold
GB_THRESHOLD  = 0.55   # GradientBoosting tiebreaker


def _load(path):
    if path not in _MODEL_CACHE:
        if not os.path.exists(path):
            return None
        _MODEL_CACHE[path] = joblib.load(path)
    return _MODEL_CACHE[path]


def _get_features(df, direction, params=None):
    params = {**DEFAULT_PARAMS, **(params or {})}
    try:
        market = prepare_market(df, params)
    except Exception:
        return None
    row = market.iloc[-1].copy()
    row["direction_num"] = 1 if direction == "BUY" else -1

    # Add new features if not already present
    if "minute" not in row.index and "time" in df.columns:
        t = pd.to_datetime(df["time"].iloc[-1])
        row["minute"]         = int(t.minute)
        row["session_london"] = 1 if 7 <= t.hour < 12 else 0
        row["session_ny"]     = 1 if 12 <= t.hour < 17 else 0
    if "atr_percentile_20d" not in row.index:
        # approximate with last available bars
        atr_col = None
        for c in ["atr", "atr_series"]:
            if c in market.columns:
                atr_col = c; break
        if atr_col:
            tail = market[atr_col].iloc[-5760:] if len(market) > 5760 else market[atr_col]
            curr = float(row.get(atr_col, 0))
            row["atr_percentile_20d"] = float((tail <= curr).mean())
        else:
            row["atr_percentile_20d"] = 0.5

    features = {}
    for col in FEATURE_COLUMNS:
        val = row.get(col, 0.0)
        try:
            v = float(val)
            features[col] = 0.0 if (np.isnan(v) or np.isinf(v)) else v
        except Exception:
            features[col] = 0.0
    return pd.DataFrame([features], columns=FEATURE_COLUMNS)


class EnsembleFilter:
    """
    Dual-model ML filter. Falls back to single XGBoost if LightGBM not trained.

    Decision logic:
        XGB ✅ AND LGB ✅  → TRADE
        XGB ✅ XOR LGB ✅  → GradientBoosting tiebreaker
        XGB ❌ AND LGB ❌  → SKIP
        Missing model      → Fall back to single XGBoost
    """

    def __init__(self, config=None):
        self.config = config or {}
        ml_cfg = self.config.get("ml_filter", {})
        self.enabled = bool(ml_cfg.get("enabled", False))
        root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        models_dir = os.path.join(root, "models")

        self.xgb_path = os.path.join(models_dir, "xgboost_retrained.joblib")
        if not os.path.exists(self.xgb_path):
            # fall back to original model
            self.xgb_path = os.path.join(root, ml_cfg.get("model_path", "models/xgboost_trade_filter.joblib"))

        self.lgb_path = os.path.join(models_dir, "lightgbm_retrained.joblib")
        self.gb_path  = os.path.join(models_dir, "gradient_boosting_retrained.joblib")

        self.xgb_threshold = float(ml_cfg.get("threshold", XGB_THRESHOLD))
        self.lgb_threshold = LGB_THRESHOLD
        self.gb_threshold  = GB_THRESHOLD
        self.log_prob      = bool(ml_cfg.get("min_probability_log", True))
        self.params        = self.config.get("strategies", {}).get("ema_adx", {})

    def approve(self, df, direction):
        """
        Returns (approved: bool, probs: dict).
        probs contains xgb, lgb, gb keys and 'reason'.
        """
        if not self.enabled:
            return True, {"xgb": 1.0, "lgb": 1.0, "reason": "ML_DISABLED"}

        features = _get_features(df, direction, self.params)
        if features is None:
            return False, {"reason": "FEATURE_ERROR"}

        probs = {}

        # XGBoost (always required)
        xgb = _load(self.xgb_path)
        if xgb is None:
            return True, {"reason": "NO_XGB_MODEL"}
        probs["xgb"] = float(xgb.predict_proba(features)[0, 1])

        # LightGBM (ensemble partner)
        lgb = _load(self.lgb_path)
        if lgb is not None:
            probs["lgb"] = float(lgb.predict_proba(features)[0, 1])
        else:
            # No LGB model yet — single XGB mode
            approved = probs["xgb"] >= self.xgb_threshold
            probs["reason"] = "XGB_ONLY"
            if self.log_prob:
                print(f"[ML] XGB={probs['xgb']:.3f} thresh={self.xgb_threshold} | {'PASS' if approved else 'BLOCK'} (single model)")
            return approved, probs

        # GradientBoosting tiebreaker
        gb = _load(self.gb_path)
        if gb is not None:
            probs["gb"] = float(gb.predict_proba(features)[0, 1])
        else:
            probs["gb"] = 0.5  # neutral

        xgb_ok = probs["xgb"] >= self.xgb_threshold
        lgb_ok  = probs["lgb"] >= self.lgb_threshold

        if xgb_ok and lgb_ok:
            approved = True
            probs["reason"] = "BOTH_AGREE"
        elif xgb_ok ^ lgb_ok:
            approved = probs["gb"] >= self.gb_threshold
            probs["reason"] = f"GB_TIEBREAK_{'PASS' if approved else 'FAIL'}"
        else:
            approved = False
            probs["reason"] = "BOTH_REJECT"

        if self.log_prob:
            print(f"[ML] XGB={probs['xgb']:.3f} LGB={probs['lgb']:.3f} GB={probs['gb']:.3f} | {probs['reason']} | {'PASS' if approved else 'BLOCK'}")

        return approved, probs
