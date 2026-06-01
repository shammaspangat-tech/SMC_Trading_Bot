import numpy as np
import pandas as pd


def calculate_atr_series(df, period=14):
    high = df['high'].astype(float)
    low = df['low'].astype(float)
    close = df['close'].astype(float)
    tr = pd.concat([
        high - low,
        (high - close.shift(1)).abs(),
        (low - close.shift(1)).abs(),
    ], axis=1).max(axis=1)
    return tr.rolling(window=period, min_periods=1).mean()


def find_swings(data, depth=10):
    swings = np.zeros(len(data))
    for i in range(depth, len(data) - depth):
        if all(data[i] >= data[i - depth:i]) and all(data[i] >= data[i + 1:i + depth + 1]):
            swings[i] = 1
        elif all(data[i] <= data[i - depth:i]) and all(data[i] <= data[i + 1:i + depth + 1]):
            swings[i] = -1
    return swings


def get_last_swing(data, depth=10):
    offset = max(0, len(data) - 160)
    recent = data[offset:]
    swings = find_swings(recent, depth)
    for i in range(len(swings) - 1, depth, -1):
        if swings[i] == 1:
            return "HIGH", recent[i]
        if swings[i] == -1:
            return "LOW", recent[i]
    return None, 0


def _recent_swings(df, depth=5, lookback=120):
    start = max(0, len(df) - lookback)
    highs = df['high'].astype(float).values[start:]
    lows = df['low'].astype(float).values[start:]
    high_swings = find_swings(highs, depth)
    low_swings = find_swings(lows, depth)

    swing_highs = [(start + i, highs[i]) for i in range(len(highs)) if high_swings[i] == 1]
    swing_lows = [(start + i, lows[i]) for i in range(len(lows)) if low_swings[i] == -1]
    return swing_highs, swing_lows


def get_fvg(df, lookback=30, atr_period=14, min_gap_atr=0.05, displacement_atr=0.5):
    """
    Detects the most recent unmitigated fair value gap in the recent window.
    The middle candle must show displacement, and the current close must return
    into the gap zone before the signal is considered actionable.
    """
    if len(df) < max(3, atr_period + 2):
        return None, 0, 0, False

    current_price = float(df['close'].iloc[-1])
    atr = float(calculate_atr_series(df, atr_period).iloc[-1])
    min_gap = atr * min_gap_atr
    min_body = atr * displacement_atr

    start = max(2, len(df) - lookback)
    for i in range(len(df) - 1, start - 1, -1):
        c1 = df.iloc[i - 2]
        c2 = df.iloc[i - 1]
        c3 = df.iloc[i]
        body = abs(float(c2['close']) - float(c2['open']))

        if body < min_body:
            continue

        if float(c3['low']) > float(c1['high']):
            top = float(c3['low'])
            bot = float(c1['high'])
            if top - bot >= min_gap:
                return "BULLISH_FVG", top, bot, bot <= current_price <= top

        if float(c3['high']) < float(c1['low']):
            top = float(c1['low'])
            bot = float(c3['high'])
            if top - bot >= min_gap:
                return "BEARISH_FVG", top, bot, bot <= current_price <= top

    return None, 0, 0, False


def get_order_block(df, bias, depth=10, atr_period=14, displacement_atr=0.8):
    """
    Finds the latest simple order block with displacement confirmation.
    Bullish: last bearish candle followed by a move through its high.
    Bearish: last bullish candle followed by a move through its low.
    """
    if len(df) < max(depth + 4, atr_period + 4):
        return 0, 0

    atr = float(calculate_atr_series(df, atr_period).iloc[-1])
    min_move = atr * displacement_atr

    for i in range(len(df) - 4, depth, -1):
        candle = df.iloc[i]
        future = df.iloc[i + 1:i + 4]
        candle_high = float(candle['high'])
        candle_low = float(candle['low'])

        if bias == "BULLISH" and float(candle['close']) < float(candle['open']):
            displacement = float(future['high'].max()) - candle_high
            if displacement >= min_move and float(future['close'].max()) > candle_high:
                return candle_high, candle_low

        if bias == "BEARISH" and float(candle['close']) > float(candle['open']):
            displacement = candle_low - float(future['low'].min())
            if displacement >= min_move and float(future['close'].min()) < candle_low:
                return candle_high, candle_low

    return 0, 0


def get_market_structure(df, depth=5):
    """
    Uses confirmed swing highs/lows instead of one-candle comparisons.
    Returns BULLISH for higher high plus higher low, BEARISH for lower high
    plus lower low, otherwise RANGING.
    """
    if len(df) < 40:
        return "RANGING"

    swing_highs, swing_lows = _recent_swings(df, depth=depth)
    if len(swing_highs) < 2 or len(swing_lows) < 2:
        return "RANGING"

    prev_high, last_high = swing_highs[-2][1], swing_highs[-1][1]
    prev_low, last_low = swing_lows[-2][1], swing_lows[-1][1]

    if last_high > prev_high and last_low > prev_low:
        return "BULLISH"
    if last_high < prev_high and last_low < prev_low:
        return "BEARISH"

    return "RANGING"
