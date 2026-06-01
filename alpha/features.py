"""
alpha/features.py — SMC Bot FINAL
Feature engineering for XGBoost and HMM models.

All features are GENUINELY LAGGED — no forward-looking data.
Bug 2 from reference doc is fixed here: return_1/3/12 removed,
replaced with properly lagged equivalents.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from typing import Optional


# ── CORE FEATURE SET ─────────────────────────────────────────────────────────
# All features valid at signal time (bar i) — only use data from bar i and earlier

FEATURE_COLUMNS = [
    # Trend
    "ema_separation",      # (ema_short - ema_long) / ATR
    "ema_slope_norm",      # slope of ema_short over 4 bars / ATR
    "distance_to_ema_short",  # (close[i-1] - ema_short[i-1]) / ATR
    "distance_to_ema_long",   # (close[i-1] - ema_long[i-1]) / ATR

    # Momentum (all lagged)
    "momentum_5",          # (close[i-1] - close[i-6]) / ATR
    "momentum_20",         # (close[i-1] - close[i-21]) / ATR

    # Volatility (all lagged)
    "atr",                 # 14-bar ATR
    "atr_ratio",           # ATR / ATR_50 — volatility regime
    "vol_12",              # std of last 12 returns (shifted 1)
    "range_atr",           # (high - low) / ATR — bar expansion

    # Candle shape
    "candle_body_atr",     # abs(close - open) / ATR
    "upper_wick_atr",      # (high - max(close,open)) / ATR
    "lower_wick_atr",      # (min(close,open) - low) / ATR

    # Trend strength
    "adx",
    "di_plus",
    "di_minus",

    # Session / time
    "hour",
    "weekday",

    # Direction of the signal
    "direction_num",       # 1 = BUY, -1 = SELL
]


def build_features(df: pd.DataFrame,
                   short_ema:  int = 50,
                   long_ema:   int = 200,
                   atr_period: int = 14,
                   adx_period: int = 14) -> pd.DataFrame:
    """
    Computes all features on the full DataFrame.
    Returns a new DataFrame with feature columns added.
    All calculations use only past data (shift(1) where needed).
    """
    out   = df.copy()
    close = out["close"].astype(float)
    high  = out["high"].astype(float)
    low   = out["low"].astype(float)
    open_ = out["open"].astype(float)

    # ── EMA ──────────────────────────────────────────────────────────────
    ema_s = close.ewm(span=short_ema, adjust=False).mean()
    ema_l = close.ewm(span=long_ema,  adjust=False).mean()

    # ── ATR ──────────────────────────────────────────────────────────────
    tr = pd.concat([
        high - low,
        (high - close.shift(1)).abs(),
        (low  - close.shift(1)).abs(),
    ], axis=1).max(axis=1)
    atr    = tr.rolling(atr_period, min_periods=1).mean()
    atr_50 = tr.rolling(50, min_periods=10).mean()
    safe_atr = atr.replace(0, np.nan)

    # ── ADX / DI ─────────────────────────────────────────────────────────
    try:
        from ta_replacement import ADXIndicator
        _adx_obj = ADXIndicator(high=high, low=low, close=close, window=adx_period)
        adx_series = _adx_obj.adx()
        dip_series = _adx_obj.adx_pos()
        dim_series = _adx_obj.adx_neg()
    except Exception:
        adx_series = pd.Series(np.zeros(len(close)), index=close.index)
        dip_series = pd.Series(np.zeros(len(close)), index=close.index)
        dim_series = pd.Series(np.zeros(len(close)), index=close.index)

    # ── FEATURES ─────────────────────────────────────────────────────────
    out["atr"]       = atr
    out["atr_ratio"] = atr / atr_50.replace(0, np.nan)
    out["adx"]       = adx_series
    out["di_plus"]   = dip_series
    out["di_minus"]  = dim_series

    out["ema_short"]  = ema_s
    out["ema_long"]   = ema_l

    # EMA separation (current bar — not future)
    out["ema_separation"] = (ema_s - ema_l) / safe_atr

    # EMA slope over 4 bars (current bar — lagged internally)
    out["ema_slope_norm"] = (ema_s - ema_s.shift(4)) / safe_atr

    # Distance features: use shift(1) so at signal time (bar i) we use bar i-1
    out["distance_to_ema_short"] = (close.shift(1) - ema_s.shift(1)) / safe_atr.shift(1)
    out["distance_to_ema_long"]  = (close.shift(1) - ema_l.shift(1)) / safe_atr.shift(1)

    # Momentum: shift(1) means most recent bar is i-1, 5 bars ago is i-6
    out["momentum_5"]  = (close.shift(1) - close.shift(6))  / safe_atr.shift(1)
    out["momentum_20"] = (close.shift(1) - close.shift(21)) / safe_atr.shift(1)

    # Volatility of returns: shift(1) so bar i not included
    ret = close.pct_change(1).shift(1)
    out["vol_12"] = ret.rolling(12, min_periods=4).std()

    # Candle shape (current bar — open/high/low/close are all known at close)
    out["range_atr"]       = (high - low)                          / safe_atr
    out["candle_body_atr"] = (close - open_).abs()                 / safe_atr
    out["upper_wick_atr"]  = (high  - pd.concat([close, open_], axis=1).max(axis=1)) / safe_atr
    out["lower_wick_atr"]  = (pd.concat([close, open_], axis=1).min(axis=1) - low)   / safe_atr

    # Time
    times         = pd.to_datetime(out["time"])
    out["hour"]   = times.dt.hour
    out["weekday"]= times.dt.weekday

    return out


def get_feature_row(df: pd.DataFrame, direction: str, **kwargs) -> pd.Series:
    """
    Returns the feature vector for the LAST bar in df.
    Used for live ML inference.
    """
    features = build_features(df, **kwargs)
    row = features.iloc[-1][FEATURE_COLUMNS].copy()
    row["direction_num"] = 1 if direction == "BUY" else -1
    return row.replace([np.inf, -np.inf], np.nan).fillna(0)
