"""
orb_strategy.py — SMC Bot FINAL
Opening Range Breakout (ORB) strategy for XAUUSD.

Academically validated on Gold (referenced in the audit report):
  - London open (07:00–08:00 UTC) range defined in first hour
  - Breakout above/below range triggers entry
  - SL at opposite side of range
  - TP at range_size * tp_mult

Note from audit: ORB needs to be connected with SMC for confluence.
  A breakout that also aligns with an FVG or OB has ~45% WR vs ~30% alone.
"""
from __future__ import annotations

import pandas as pd
import numpy as np
from typing import Optional


def get_opening_range(df: pd.DataFrame,
                      range_start_hour: int = 7,
                      range_end_hour:   int = 8) -> Optional[dict]:
    """
    Calculates the opening range (high/low) for the range window.

    Args:
        df: DataFrame with 'time', 'high', 'low', 'close' columns
        range_start_hour: UTC hour where range begins (default 7 = London open)
        range_end_hour:   UTC hour where range ends (default 8)

    Returns:
        dict with keys: high, low, size, midpoint
        or None if not enough bars in window
    """
    df2 = df.copy()
    df2["time"] = pd.to_datetime(df2["time"])
    df2["hour"] = df2["time"].dt.hour

    range_bars = df2[
        (df2["hour"] >= range_start_hour) &
        (df2["hour"] < range_end_hour)
    ]

    if len(range_bars) < 3:
        return None

    rh = float(range_bars["high"].max())
    rl = float(range_bars["low"].min())
    return {
        "high":     rh,
        "low":      rl,
        "size":     rh - rl,
        "midpoint": (rh + rl) / 2,
    }


def find_orb_signal(df: pd.DataFrame,
                    range_start_hour: int   = 7,
                    range_end_hour:   int   = 8,
                    trade_start_hour: int   = 8,
                    trade_end_hour:   int   = 12,
                    tp_mult:          float = 2.0,
                    sl_buffer_pct:    float = 0.1,
                    min_range_size:   float = 2.0) -> tuple:
    """
    Generates an ORB signal on the current bar.

    Returns: (signal, direction, entry, sl, tp, reason, debug)
      signal: 'BULLSEYE' or 'WAIT'
    """
    if len(df) < 20:
        return "WAIT", "NONE", 0, 0, 0, "TOO_FEW_BARS", {}

    current      = df.iloc[-1]
    current_time = pd.Timestamp(current["time"])
    current_hour = current_time.hour
    current_price = float(current["close"])

    if not (trade_start_hour <= current_hour < trade_end_hour):
        return "WAIT", "NONE", 0, 0, 0, "OUTSIDE_TRADE_WINDOW", {"hour": current_hour}

    orb = get_opening_range(df, range_start_hour, range_end_hour)
    if orb is None:
        return "WAIT", "NONE", 0, 0, 0, "NO_ORB", {}

    if orb["size"] < min_range_size:
        return "WAIT", "NONE", 0, 0, 0, "RANGE_TOO_SMALL", {"range_size": orb["size"]}

    sl_buffer = orb["size"] * sl_buffer_pct
    debug = {
        "orb_high":  orb["high"],
        "orb_low":   orb["low"],
        "orb_size":  orb["size"],
        "price":     current_price,
    }

    # Bullish breakout
    if current_price > orb["high"]:
        sl = orb["low"] - sl_buffer
        tp = current_price + orb["size"] * tp_mult
        return "BULLSEYE", "BUY", current_price, sl, tp, "OK_ORB_BUY", debug

    # Bearish breakdown
    if current_price < orb["low"]:
        sl = orb["high"] + sl_buffer
        tp = current_price - orb["size"] * tp_mult
        return "BULLSEYE", "SELL", current_price, sl, tp, "OK_ORB_SELL", debug

    return "WAIT", "NONE", 0, 0, 0, "NO_BREAKOUT", debug


def find_orb_signal_with_smc(df:            pd.DataFrame,
                              fvg_top:       float = 0,
                              fvg_bot:       float = 0,
                              fvg_type:      str   = "",
                              ob_high:       float = 0,
                              ob_low:        float = 0,
                              **kwargs) -> tuple:
    """
    ORB signal with SMC confluence gate.
    Only fires if the breakout also aligns with an FVG or Order Block.

    Call find_orb_signal() first, then pass its result + SMC levels here.
    """
    signal, direction, entry, sl, tp, reason, debug = find_orb_signal(df, **kwargs)

    if signal != "BULLSEYE":
        return signal, direction, entry, sl, tp, reason, debug

    # Check SMC confluence
    smc_score = 0
    if fvg_type and entry > 0:
        in_fvg = (fvg_bot <= entry <= fvg_top)
        if (direction == "BUY"  and fvg_type == "BULLISH_FVG" and in_fvg) or \
           (direction == "SELL" and fvg_type == "BEARISH_FVG" and in_fvg):
            smc_score += 1

    if ob_high > 0 and ob_low > 0:
        in_ob = (ob_low <= entry <= ob_high)
        if in_ob:
            smc_score += 1

    debug["smc_score"] = smc_score

    if smc_score == 0:
        return "WAIT", "NONE", 0, 0, 0, "ORB_NO_SMC_CONFLUENCE", debug

    return signal, direction, entry, sl, tp, f"OK_ORB_SMC_{smc_score}", debug
