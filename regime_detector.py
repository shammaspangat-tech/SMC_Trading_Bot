import os

import pandas as pd

from indicators import calculate_atr_series, get_market_structure


def _safe_float(value, default=0.0):
    try:
        if pd.isna(value):
            return default
        return float(value)
    except Exception:
        return default


def detect_market_regime(df, config=None):
    """
    Classify the current market into a small set of execution regimes.
    Returns a dict so live trading, logging, and validation can use the same
    regime metadata without coupling to a class.
    """
    config = config or {}
    if config.get("enabled") and config.get("model_path"):
        return _detect_hmm_regime(df, config)

    if df is None or len(df) < int(config.get("min_bars", 80)):
        return {
            "name": "UNKNOWN",
            "direction": "NONE",
            "risk_multiplier": float(config.get("unknown_risk_multiplier", 0.0)),
            "allow_trading": bool(config.get("trade_unknown", False)),
            "reason": "TOO_FEW_BARS",
        }

    close = df["close"].astype(float)
    high = df["high"].astype(float)
    low = df["low"].astype(float)
    atr_period = int(config.get("atr_period", 14))
    adx_period = int(config.get("adx_period", 14))
    ema_fast_period = int(config.get("ema_fast", 50))
    ema_slow_period = int(config.get("ema_slow", 200))

    atr = calculate_atr_series(df, atr_period)
    curr_atr = _safe_float(atr.iloc[-1])
    atr_median = _safe_float(atr.tail(int(config.get("volatility_lookback", 96))).median(), curr_atr)
    volatility_ratio = curr_atr / atr_median if atr_median > 0 else 1.0

    ema_fast = close.ewm(span=ema_fast_period, adjust=False).mean()
    ema_slow = close.ewm(span=ema_slow_period, adjust=False).mean()
    ema_distance_atr = abs(_safe_float(ema_fast.iloc[-1] - ema_slow.iloc[-1])) / curr_atr if curr_atr > 0 else 0.0
    ema_slope_atr = _safe_float(ema_fast.iloc[-1] - ema_fast.iloc[-4]) / curr_atr if curr_atr > 0 and len(ema_fast) > 4 else 0.0

    try:
        from ta_replacement import ADXIndicator

        adx = ADXIndicator(high=high, low=low, close=close, window=adx_period).adx()
        curr_adx = _safe_float(adx.iloc[-1])
    except Exception:
        curr_adx = 0.0

    structure = get_market_structure(df, depth=int(config.get("structure_depth", 5)))
    trend_direction = "BULLISH" if ema_fast.iloc[-1] > ema_slow.iloc[-1] else "BEARISH"
    if structure in ("BULLISH", "BEARISH"):
        trend_direction = structure

    high_vol_threshold = float(config.get("high_volatility_ratio", 1.75))
    trend_adx = float(config.get("trend_adx", 20))
    trend_distance = float(config.get("trend_ema_distance_atr", 0.35))
    range_adx = float(config.get("range_adx", 15))
    range_distance = float(config.get("range_ema_distance_atr", 0.20))

    if volatility_ratio >= high_vol_threshold:
        name = "HIGH_VOLATILITY"
    elif curr_adx >= trend_adx and ema_distance_atr >= trend_distance and structure != "RANGING":
        name = "TRENDING"
    elif curr_adx <= range_adx and ema_distance_atr <= range_distance:
        name = "RANGING"
    else:
        name = "TRANSITION"

    profiles = config.get("profiles", {})
    profile = profiles.get(name, {})
    allow_trading = bool(profile.get("allow_trading", name in ("TRENDING", "TRANSITION")))
    risk_multiplier = float(profile.get("risk_multiplier", {
        "TRENDING": 1.0,
        "TRANSITION": 0.65,
        "RANGING": 0.35,
        "HIGH_VOLATILITY": 0.25,
        "UNKNOWN": 0.0,
    }.get(name, 0.5)))

    return {
        "name": name,
        "direction": trend_direction if name != "RANGING" else "NONE",
        "structure": structure,
        "adx": curr_adx,
        "atr": curr_atr,
        "volatility_ratio": volatility_ratio,
        "ema_distance_atr": ema_distance_atr,
        "ema_slope_atr": ema_slope_atr,
        "risk_multiplier": risk_multiplier,
        "allow_trading": allow_trading,
        "reason": "OK" if allow_trading else f"REGIME_BLOCK_{name}",
    }


def _detect_hmm_regime(df, config):
    fallback_allow = bool(config.get("fallback_allow_trading", True))
    model_path = str(config.get("model_path", ""))
    if not os.path.isabs(model_path):
        model_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), model_path)

    if df is None or len(df) < 80:
        return {
            "name": "UNKNOWN",
            "direction": "NONE",
            "risk_multiplier": 1.0 if fallback_allow else 0.0,
            "allow_trading": fallback_allow,
            "reason": "HMM_TOO_FEW_BARS",
        }

    try:
        from market_regime_hmm import HMMMarketRegimeDetector

        detector = HMMMarketRegimeDetector.load(model_path)
        predictions = detector.predict(df)
        if predictions.empty:
            return {
                "name": "UNKNOWN",
                "direction": "NONE",
                "risk_multiplier": 1.0 if fallback_allow else 0.0,
                "allow_trading": fallback_allow,
                "reason": "HMM_EMPTY_PREDICTION",
            }

        latest = predictions.iloc[-1]
        name = str(latest.get("regime", "UNKNOWN"))
        confidence = _safe_float(latest.get("confidence", 0.0))
        block_chaotic = bool(config.get("block_chaotic", True))
        allow_trading = bool(latest.get("allow_trading", fallback_allow))
        if block_chaotic and name == "CHAOTIC":
            allow_trading = False

        return {
            "name": name,
            "direction": "NONE",
            "risk_multiplier": _safe_float(latest.get("risk_multiplier", 0.0 if not allow_trading else 1.0)),
            "allow_trading": allow_trading,
            "confidence": confidence,
            "state": int(latest.get("state", -1)),
            "reason": "OK" if allow_trading else f"REGIME_BLOCK_{name}",
        }
    except Exception as exc:
        return {
            "name": "UNKNOWN",
            "direction": "NONE",
            "risk_multiplier": 1.0 if fallback_allow else 0.0,
            "allow_trading": fallback_allow,
            "reason": f"HMM_FALLBACK_{type(exc).__name__}",
        }
