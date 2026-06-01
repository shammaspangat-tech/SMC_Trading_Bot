import pandas as pd

from indicators import calculate_atr_series


def detect_liquidity_sweep(df, direction=None, lookback=30, atr_period=14,
                           min_rejection_atr=0.20, close_back_inside=True):
    """
    Detect a stop-hunt through recent swing liquidity followed by rejection.
    BUY setup: current low sweeps prior lows and closes back above that pool.
    SELL setup: current high sweeps prior highs and closes back below that pool.
    """
    if df is None or len(df) < max(lookback + 2, atr_period + 2):
        return {"detected": False, "side": "NONE", "level": 0.0, "reason": "TOO_FEW_BARS"}

    recent = df.iloc[-(lookback + 1):-1]
    current = df.iloc[-1]
    atr = float(calculate_atr_series(df, atr_period).iloc[-1])
    min_rejection = atr * float(min_rejection_atr)

    prior_low = float(recent["low"].astype(float).min())
    prior_high = float(recent["high"].astype(float).max())
    low = float(current["low"])
    high = float(current["high"])
    close = float(current["close"])

    swept_low = low < prior_low and (not close_back_inside or close > prior_low)
    swept_high = high > prior_high and (not close_back_inside or close < prior_high)

    buy_rejection = swept_low and (close - low) >= min_rejection
    sell_rejection = swept_high and (high - close) >= min_rejection

    if direction == "BUY" and buy_rejection:
        return {"detected": True, "side": "BUY", "level": prior_low, "swept_by": prior_low - low, "reason": "BUY_SIDE_LIQUIDITY_SWEEP"}
    if direction == "SELL" and sell_rejection:
        return {"detected": True, "side": "SELL", "level": prior_high, "swept_by": high - prior_high, "reason": "SELL_SIDE_LIQUIDITY_SWEEP"}
    if direction is None:
        if buy_rejection:
            return {"detected": True, "side": "BUY", "level": prior_low, "swept_by": prior_low - low, "reason": "BUY_SIDE_LIQUIDITY_SWEEP"}
        if sell_rejection:
            return {"detected": True, "side": "SELL", "level": prior_high, "swept_by": high - prior_high, "reason": "SELL_SIDE_LIQUIDITY_SWEEP"}

    return {
        "detected": False,
        "side": "NONE",
        "level": prior_low if direction == "BUY" else prior_high,
        "reason": "NO_LIQUIDITY_SWEEP",
    }
