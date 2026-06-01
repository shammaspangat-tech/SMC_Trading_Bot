import pandas as pd
import indicators
from liquidity_sweep import detect_liquidity_sweep

from ta_replacement import RSIIndicator
from ta_replacement import AverageTrueRange
from ta_replacement import ADXIndicator

def calculate_atr(df, period=14):
    """
    Standard ATR calculation using ta library.
    """
    atr_indicator = AverageTrueRange(
        high=df["high"].astype(float),
        low=df["low"].astype(float),
        close=df["close"].astype(float),
        window=period
    )

    return atr_indicator.average_true_range().iloc[-1]


def calculate_rsi(df, period=14):
    """
    Standard RSI calculation using ta library.
    """
    rsi_indicator = RSIIndicator(
        close=df["close"].astype(float),
        window=period
    )

    return rsi_indicator.rsi().iloc[-1]

def get_ema(df, period=200):
    """Returns latest EMA value."""
    return df['close'].ewm(span=period, adjust=False).mean().iloc[-1]


def get_bias(df):
    """
    Bias detection — either condition sufficient for a directional view.
    1. Price vs EMA200
    2. Market Structure (HH+HL or LH+LL)

    FIX: previously required BOTH to agree, producing 100% NEUTRAL on real data.
    Now: if either agrees with the other (or both agree), return that direction.
    Both must disagree to return NEUTRAL.

    Returns: 'BULLISH', 'BEARISH', or 'NEUTRAL'
    """
    ema200 = get_ema(df)
    current_price = df['close'].iloc[-1]

    ema_bias = "BULLISH" if current_price > ema200 else "BEARISH"
    structure_bias = indicators.get_market_structure(df)  # 'BULLISH', 'BEARISH', or 'RANGING'

    # If both are directional and agree → strong signal
    if ema_bias == "BULLISH" and structure_bias == "BULLISH":
        return "BULLISH"
    if ema_bias == "BEARISH" and structure_bias == "BEARISH":
        return "BEARISH"

    # If structure is ranging but EMA has clear direction → use EMA
    if structure_bias == "RANGING":
        return ema_bias

    # Both directional but disagree → NEUTRAL (genuine conflict)
    return "NEUTRAL"


def find_trade_signal(df):
    """
    Full SMC Confluence Strategy:
    1. EMA200 + Market Structure Bias (loosened: either condition sufficient)
    2. FVG Detection (price must RETURN to zone)
    3. Order Block confluence
    4. Swing level proximity check

    Returns: (signal, direction, top, bot, sl, tp, reason, debug)
    signal: 'BULLSEYE' or 'WAIT'
    direction: 'BUY' or 'SELL'
    reason: short text explaining why 'WAIT' was returned (or 'OK' when BULLSEYE)
    """
    if len(df) < 210:
        debug = {"len": len(df)}
        return "WAIT", "NONE", 0, 0, 0, 0, "TOO_FEW_BARS", debug

    current_price = df['close'].iloc[-1]

    # --- STEP 1: GET BIAS ---
    bias = get_bias(df)
    if bias == "NEUTRAL":
        debug = {"bias": bias}
        return "WAIT", "NONE", 0, 0, 0, 0, "NEUTRAL_BIAS", debug

    # --- STEP 2: FVG CHECK (price must be IN the zone) ---
    fvg_type, fvg_top, fvg_bot, price_in_zone = indicators.get_fvg(df)

    if not fvg_type or not price_in_zone:
        debug = {"fvg_type": fvg_type, "price_in_zone": bool(price_in_zone)}
        return "WAIT", "NONE", 0, 0, 0, 0, "NO_FVG_OR_NOT_IN_ZONE", debug

    # Bias and FVG must match
    if bias == "BULLISH" and fvg_type != "BULLISH_FVG":
        debug = {"bias": bias, "fvg_type": fvg_type}
        return "WAIT", "NONE", 0, 0, 0, 0, "FVG_MISMATCH", debug
    if bias == "BEARISH" and fvg_type != "BEARISH_FVG":
        debug = {"bias": bias, "fvg_type": fvg_type}
        return "WAIT", "NONE", 0, 0, 0, 0, "FVG_MISMATCH", debug

    # --- STEP 3: ORDER BLOCK CONFLUENCE ---
    ob_high, ob_low = indicators.get_order_block(df, bias)
    ob_nearby = False
    if ob_high > 0 and ob_low > 0:
        ob_nearby = ob_low <= current_price <= ob_high

    # --- STEP 4: SWING LEVEL CHECK ---
    swing_type, swing_price = indicators.get_last_swing(df['high'].values)
    near_swing = abs(current_price - swing_price) < 3.0  # within $3 for Gold

    # --- STEP 5: CONFLUENCE SCORE ---
    # FIX: comment said "Minimum 2 out of 3" but code checked < 1 (only required 1).
    # Now correctly requires >= 2 out of 3 factors:
    #   price_in_zone (FVG entry), ob_nearby (Order Block), near_swing (Swing level)
    confluence = sum([bool(price_in_zone), bool(ob_nearby), bool(near_swing)])
    if confluence < 2:
        debug = {
            "price_in_zone": bool(price_in_zone),
            "ob_high": ob_high,
            "ob_low": ob_low,
            "ob_nearby": bool(ob_nearby),
            "swing_price": float(swing_price),
            "near_swing": bool(near_swing),
            "confluence": int(confluence),
        }
        return "WAIT", "NONE", 0, 0, 0, 0, "NO_CONFLUENCE", debug

    # --- STEP 6: CALCULATE SL/TP ---
    if bias == "BULLISH":
        sl = fvg_bot - 0.50  # Below FVG bottom
        sl_distance = abs(current_price - sl)
        tp = current_price + (sl_distance * 3)  # 1:3 RR
        debug = {
            "bias": bias,
            "fvg_type": fvg_type,
            "fvg_top": float(fvg_top),
            "fvg_bot": float(fvg_bot),
            "price_in_zone": bool(price_in_zone),
            "ob_high": ob_high,
            "ob_low": ob_low,
            "ob_nearby": bool(ob_nearby),
            "swing_price": float(swing_price),
            "near_swing": bool(near_swing),
            "confluence": int(confluence),
        }
        return "BULLSEYE", "BUY", fvg_top, fvg_bot, sl, tp, "OK", debug

    else:  # BEARISH
        sl = fvg_top + 0.50  # Above FVG top
        sl_distance = abs(sl - current_price)
        tp = current_price - (sl_distance * 3)  # 1:3 RR
        debug = {
            "bias": bias,
            "fvg_type": fvg_type,
            "fvg_top": float(fvg_top),
            "fvg_bot": float(fvg_bot),
            "price_in_zone": bool(price_in_zone),
            "ob_high": ob_high,
            "ob_low": ob_low,
            "ob_nearby": bool(ob_nearby),
            "swing_price": float(swing_price),
            "near_swing": bool(near_swing),
            "confluence": int(confluence),
        }
        return "BULLSEYE", "SELL", fvg_top, fvg_bot, sl, tp, "OK", debug


def find_trade_signal_institutional_smc(df,
                                        regime=None,
                                        atr_period=14,
                                        fvg_lookback=40,
                                        min_gap_atr=0.04,
                                        displacement_atr=0.45,
                                        ob_displacement_atr=0.75,
                                        swing_proximity_atr=0.65,
                                        min_confluence=3,
                                        require_liquidity_sweep=True,
                                        sweep_lookback=30,
                                        sl_buffer_atr=0.25,
                                        tp_mult=3.0):
    """
    Institutional SMC variant:
    - requires directional regime/bias alignment
    - looks for return into a displacement FVG
    - confirms order block, swing liquidity, and optional sweep/rejection
    - sizes SL/TP from ATR so it adapts to the regime's volatility
    """
    min_bars = max(220, atr_period + fvg_lookback + 5)
    if len(df) < min_bars:
        return "WAIT", "NONE", 0, 0, 0, 0, "TOO_FEW_BARS", {"len": len(df)}

    regime = regime or {}
    bias = get_bias(df)
    regime_direction = regime.get("direction", "NONE")
    if regime_direction == "BULLISH" and bias == "BEARISH":
        return "WAIT", "NONE", 0, 0, 0, 0, "REGIME_BIAS_CONFLICT", {"regime": regime, "bias": bias}
    if regime_direction == "BEARISH" and bias == "BULLISH":
        return "WAIT", "NONE", 0, 0, 0, 0, "REGIME_BIAS_CONFLICT", {"regime": regime, "bias": bias}
    if bias == "NEUTRAL":
        return "WAIT", "NONE", 0, 0, 0, 0, "NEUTRAL_BIAS", {"regime": regime, "bias": bias}

    atr = calculate_atr(df, atr_period)
    current_price = float(df["close"].iloc[-1])
    fvg_type, fvg_top, fvg_bot, price_in_zone = indicators.get_fvg(
        df,
        lookback=fvg_lookback,
        atr_period=atr_period,
        min_gap_atr=min_gap_atr,
        displacement_atr=displacement_atr,
    )
    if not fvg_type or not price_in_zone:
        return "WAIT", "NONE", 0, 0, 0, 0, "NO_FVG_OR_NOT_IN_ZONE", {
            "regime": regime,
            "bias": bias,
            "fvg_type": fvg_type,
            "price_in_zone": bool(price_in_zone),
        }

    if bias == "BULLISH" and fvg_type != "BULLISH_FVG":
        return "WAIT", "NONE", 0, 0, 0, 0, "FVG_MISMATCH", {"bias": bias, "fvg_type": fvg_type}
    if bias == "BEARISH" and fvg_type != "BEARISH_FVG":
        return "WAIT", "NONE", 0, 0, 0, 0, "FVG_MISMATCH", {"bias": bias, "fvg_type": fvg_type}

    direction = "BUY" if bias == "BULLISH" else "SELL"
    ob_high, ob_low = indicators.get_order_block(
        df,
        bias,
        atr_period=atr_period,
        displacement_atr=ob_displacement_atr,
    )
    ob_nearby = bool(ob_high > 0 and ob_low > 0 and ob_low <= current_price <= ob_high)

    swing_type, swing_price = indicators.get_last_swing(df["high"].values if direction == "SELL" else df["low"].values)
    near_swing = bool(swing_price and abs(current_price - float(swing_price)) <= atr * swing_proximity_atr)

    sweep = detect_liquidity_sweep(
        df,
        direction=direction,
        lookback=sweep_lookback,
        atr_period=atr_period,
    )
    if require_liquidity_sweep and not sweep["detected"]:
        return "WAIT", "NONE", 0, 0, 0, 0, "NO_LIQUIDITY_SWEEP", {
            "regime": regime,
            "bias": bias,
            "fvg_type": fvg_type,
            "price_in_zone": bool(price_in_zone),
            "liquidity_sweep": sweep,
        }

    confluence = sum([bool(price_in_zone), ob_nearby, near_swing, sweep["detected"]])
    debug = {
        "regime": regime,
        "bias": bias,
        "fvg_type": fvg_type,
        "fvg_top": float(fvg_top),
        "fvg_bot": float(fvg_bot),
        "price_in_zone": bool(price_in_zone),
        "ob_high": float(ob_high),
        "ob_low": float(ob_low),
        "ob_nearby": ob_nearby,
        "swing_type": swing_type,
        "swing_price": float(swing_price) if swing_price else 0.0,
        "near_swing": near_swing,
        "liquidity_sweep": sweep,
        "confluence": int(confluence),
        "atr": float(atr),
    }
    if confluence < min_confluence:
        return "WAIT", "NONE", 0, 0, 0, 0, "NO_INSTITUTIONAL_CONFLUENCE", debug

    sl_buffer = atr * sl_buffer_atr
    if direction == "BUY":
        sl = min(float(fvg_bot), float(sweep.get("level", fvg_bot))) - sl_buffer
        tp = current_price + abs(current_price - sl) * tp_mult
    else:
        sl = max(float(fvg_top), float(sweep.get("level", fvg_top))) + sl_buffer
        tp = current_price - abs(sl - current_price) * tp_mult

    return "BULLSEYE", direction, fvg_top, fvg_bot, sl, tp, "OK_INSTITUTIONAL_SMC", debug


def find_trade_signal_simple(df,
                             short_ema=50,
                             long_ema=200,
                             atr_period=14,
                             sl_atr_mult=1.5,
                             tp_mult=2.0,
                             atr_min=0.5):
    """
    Simple EMA crossover + ATR strategy.
    Entry: price crosses above/below EMA short while EMA short is above/below EMA long.
    SL: ATR * sl_atr_mult
    TP: SL * tp_mult

    Returns same tuple as find_trade_signal: (signal, direction, top, bot, sl, tp, reason, debug)
    """
    if len(df) < max(long_ema, atr_period) + 5:
        return "WAIT", "NONE", 0, 0, 0, 0, "TOO_FEW_BARS", {"len": len(df)}

    close = df['close'].astype(float)
    ema_short = close.ewm(span=short_ema, adjust=False).mean()
    ema_long = close.ewm(span=long_ema, adjust=False).mean()
    curr_close = close.iloc[-1]
    prev_close = close.iloc[-2]
    curr_ema_s = ema_short.iloc[-1]
    prev_ema_s = ema_short.iloc[-2]
    curr_ema_l = ema_long.iloc[-1]

    high = df['high'].astype(float)
    low = df['low'].astype(float)
    tr = pd.concat([high - low,
                    (high - close.shift(1)).abs(),
                    (low - close.shift(1)).abs()], axis=1).max(axis=1)
    atr = tr.rolling(window=atr_period, min_periods=1).mean().iloc[-1]

    debug = {
        'ema_short': float(curr_ema_s),
        'ema_long': float(curr_ema_l),
        'prev_close': float(prev_close),
        'curr_close': float(curr_close),
        'atr': float(atr),
    }

    if atr < atr_min:
        return "WAIT", "NONE", 0, 0, 0, 0, "LOW_VOLATILITY", debug

    if (curr_ema_s > curr_ema_l) and (prev_close <= prev_ema_s) and (curr_close > curr_ema_s):
        sl = curr_close - atr * sl_atr_mult
        tp = curr_close + (curr_close - sl) * tp_mult
        return "BULLSEYE", "BUY", curr_ema_s, curr_ema_s, sl, tp, "OK", debug

    if (curr_ema_s < curr_ema_l) and (prev_close >= prev_ema_s) and (curr_close < curr_ema_s):
        sl = curr_close + atr * sl_atr_mult
        tp = curr_close - (sl - curr_close) * tp_mult
        return "BULLSEYE", "SELL", curr_ema_s, curr_ema_s, sl, tp, "OK", debug

    return "WAIT", "NONE", 0, 0, 0, 0, "NO_SIMPLE_SIGNAL", debug


def find_trade_signal_ema_adx(df,
                              short_ema=50,
                              long_ema=200,
                              atr_period=14,
                              adx_period=14,
                              adx_min=20,
                              sl_atr_mult=1.5,
                              tp_mult=2.0,
                              atr_min=0.5,
                              min_ema_separation_atr=0.05,
                              min_slope_atr=0.01):
    """
    Professional live candidate: EMA pullback entry with ATR risk and ADX trend
    filter. This keeps the simple strategy mechanics but blocks weak/noisy trend
    conditions before a trade can be sent.
    """
    min_bars = max(long_ema, atr_period, adx_period) + 5
    if len(df) < min_bars:
        return "WAIT", "NONE", 0, 0, 0, 0, "TOO_FEW_BARS", {"len": len(df)}

    close = df['close'].astype(float)
    high = df['high'].astype(float)
    low = df['low'].astype(float)
    ema_short = close.ewm(span=short_ema, adjust=False).mean()
    ema_long = close.ewm(span=long_ema, adjust=False).mean()
    tr = pd.concat([high - low,
                    (high - close.shift(1)).abs(),
                    (low - close.shift(1)).abs()], axis=1).max(axis=1)
    atr = tr.rolling(window=atr_period, min_periods=1).mean()
    if adx_min > 0:
        adx_indicator = ADXIndicator(high=high, low=low, close=close, window=adx_period)
        adx = adx_indicator.adx()
        curr_adx = adx.iloc[-1]
    else:
        curr_adx = 0.0

    curr_close = close.iloc[-1]
    prev_close = close.iloc[-2]
    curr_ema_s = ema_short.iloc[-1]
    prev_ema_s = ema_short.iloc[-2]
    curr_ema_l = ema_long.iloc[-1]
    curr_atr = atr.iloc[-1]
    ema_separation = abs(curr_ema_s - curr_ema_l)
    ema_slope = curr_ema_s - ema_short.iloc[-4]

    debug = {
        "ema_short": float(curr_ema_s),
        "ema_long": float(curr_ema_l),
        "atr": float(curr_atr),
        "adx": float(curr_adx),
        "ema_separation": float(ema_separation),
        "ema_slope": float(ema_slope),
    }

    if curr_atr < atr_min:
        return "WAIT", "NONE", 0, 0, 0, 0, "LOW_VOLATILITY", debug
    if adx_min > 0 and curr_adx < adx_min:
        return "WAIT", "NONE", 0, 0, 0, 0, "WEAK_ADX", debug
    if min_ema_separation_atr > 0 and ema_separation < curr_atr * min_ema_separation_atr:
        return "WAIT", "NONE", 0, 0, 0, 0, "EMA_TOO_CLOSE", debug

    # ATR regime filter: only trade when volatility is above its recent median
    # This blocks the flat/choppy sessions that cause most losses
    atr_median = atr.iloc[-50:].median() if len(atr) >= 50 else atr.median()
    debug["atr_median"] = float(atr_median)
    debug["atr_regime"] = "OK" if curr_atr >= atr_median * 0.9 else "LOW"
    if curr_atr < atr_median * 0.9:
        return "WAIT", "NONE", 0, 0, 0, 0, "LOW_VOLATILITY_REGIME", debug

    buy_slope_ok = min_slope_atr <= 0 or ema_slope > curr_atr * min_slope_atr
    sell_slope_ok = min_slope_atr <= 0 or ema_slope < -curr_atr * min_slope_atr

    if (curr_ema_s > curr_ema_l and buy_slope_ok
            and prev_close <= prev_ema_s and curr_close > curr_ema_s):
        sl = curr_close - curr_atr * sl_atr_mult
        tp = curr_close + (curr_close - sl) * tp_mult
        return "BULLSEYE", "BUY", curr_ema_s, curr_ema_s, sl, tp, "OK_EMA_ADX_BUY", debug

    if (curr_ema_s < curr_ema_l and sell_slope_ok
            and prev_close >= prev_ema_s and curr_close < curr_ema_s):
        sl = curr_close + curr_atr * sl_atr_mult
        tp = curr_close - (sl - curr_close) * tp_mult
        return "BULLSEYE", "SELL", curr_ema_s, curr_ema_s, sl, tp, "OK_EMA_ADX_SELL", debug

    return "WAIT", "NONE", 0, 0, 0, 0, "NO_EMA_ADX_SIGNAL", debug


def find_trade_signal_rsi(df,
                          rsi_period=14,
                          ema_trend_period=200,
                          atr_period=14,
                          oversold=30,
                          overbought=70,
                          sl_atr_mult=1.5,
                          tp_mult=2.0,
                          atr_min=0.5):
    """
    RSI mean-reversion strategy.
    Entry: RSI < oversold -> BUY; RSI > overbought -> SELL.
    SL/TP based on ATR.
    """
    if len(df) < max(rsi_period, ema_trend_period, atr_period) + 5:
        return "WAIT", "NONE", 0, 0, 0, 0, "TOO_FEW_BARS", {"len": len(df)}

    close = df['close'].astype(float)
    high = df['high'].astype(float)
    low = df['low'].astype(float)

    delta = close.diff()
    up = delta.clip(lower=0).rolling(window=rsi_period).mean()
    down = -delta.clip(upper=0).rolling(window=rsi_period).mean()
    rs = up / down.replace(0, 1e-9)
    rsi = 100 - (100 / (1 + rs))
    curr_rsi = rsi.iloc[-1]

    ema_trend = close.ewm(span=ema_trend_period, adjust=False).mean().iloc[-1]
    curr_close = close.iloc[-1]

    tr = pd.concat([high - low,
                    (high - close.shift(1)).abs(),
                    (low - close.shift(1)).abs()], axis=1).max(axis=1)
    atr = tr.rolling(window=atr_period, min_periods=1).mean().iloc[-1]

    debug = {'rsi': float(curr_rsi), 'ema_trend': float(ema_trend), 'atr': float(atr)}
    if atr < atr_min:
        return "WAIT", "NONE", 0, 0, 0, 0, "LOW_VOLATILITY", debug

    if curr_rsi < oversold:
        sl = curr_close - atr * sl_atr_mult
        tp = curr_close + (curr_close - sl) * tp_mult
        return "BULLSEYE", "BUY", curr_close, curr_close, sl, tp, "OK_RSI_BUY", debug

    if curr_rsi > overbought:
        sl = curr_close + atr * sl_atr_mult
        tp = curr_close - (sl - curr_close) * tp_mult
        return "BULLSEYE", "SELL", curr_close, curr_close, sl, tp, "OK_RSI_SELL", debug

    return "WAIT", "NONE", 0, 0, 0, 0, "NO_RSI_SIGNAL", debug


def find_trade_signal_donchian(df,
                               lookback=20,
                               atr_period=14,
                               sl_atr_mult=1.5,
                               tp_mult=2.0,
                               atr_min=0.5):
    """
    Donchian breakout strategy.
    FIX: rolling_high/rolling_low now computed on df[:-1] (prior bar) so current
    close can legitimately exceed the channel — previously used all bars including
    current, making close > rolling_high nearly impossible.

    Entry: Close breaks above prior rolling high -> BUY; below prior rolling low -> SELL.
    SL based on ATR; TP is multiple of SL.
    """
    if len(df) < lookback + atr_period + 5:
        return "WAIT", "NONE", 0, 0, 0, 0, "TOO_FEW_BARS", {"len": len(df)}

    close = df['close'].astype(float)
    high = df['high'].astype(float)
    low = df['low'].astype(float)

    # FIX: use prior bar's rolling extremes (exclude current bar)
    rolling_high = high.iloc[:-1].rolling(window=lookback).max().iloc[-1]
    rolling_low = low.iloc[:-1].rolling(window=lookback).min().iloc[-1]
    curr_close = close.iloc[-1]

    tr = pd.concat([high - low,
                    (high - close.shift(1)).abs(),
                    (low - close.shift(1)).abs()], axis=1).max(axis=1)
    atr = tr.rolling(window=atr_period, min_periods=1).mean().iloc[-1]

    debug = {'rolling_high': float(rolling_high), 'rolling_low': float(rolling_low), 'atr': float(atr)}
    if atr < atr_min:
        return "WAIT", "NONE", 0, 0, 0, 0, "LOW_VOLATILITY", debug

    if curr_close > rolling_high:
        sl = curr_close - atr * sl_atr_mult
        tp = curr_close + (curr_close - sl) * tp_mult
        return "BULLSEYE", "BUY", rolling_high, rolling_low, sl, tp, "OK_DONCH_BUY", debug

    if curr_close < rolling_low:
        sl = curr_close + atr * sl_atr_mult
        tp = curr_close - (sl - curr_close) * tp_mult
        return "BULLSEYE", "SELL", rolling_high, rolling_low, sl, tp, "OK_DONCH_SELL", debug

    return "WAIT", "NONE", 0, 0, 0, 0, "NO_DONCH_SIGNAL", debug
