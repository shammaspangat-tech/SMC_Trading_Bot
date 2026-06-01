import MetaTrader5 as mt5


BREAKEVEN_AT_R = 1.0
TRAIL_AT_R = 1.5
TRAIL_STEP = 0.30
ATR_PERIOD = 14
TRAIL_STEP_ATR_MULT = 0.10


def manage_trailing_stop(symbol, candle_count=100):
    positions = mt5.positions_get(symbol=symbol)
    if not positions:
        return

    for pos in positions:
        try:
            _update_position_sl(pos, symbol)
        except Exception as exc:
            print(f"[TRAIL] Error managing position #{pos.ticket}: {exc}")


def _update_position_sl(pos, symbol):
    tick = mt5.symbol_info_tick(symbol)
    if not tick:
        return

    entry = pos.price_open
    sl = pos.sl
    tp = pos.tp

    if sl == 0 or tp == 0:
        return

    original_risk = abs(entry - sl)
    if original_risk <= 0:
        return

    current_price = tick.bid if pos.type == mt5.ORDER_TYPE_BUY else tick.ask
    current_r = (current_price - entry) / original_risk if pos.type == mt5.ORDER_TYPE_BUY else (entry - current_price) / original_risk
    new_sl = sl
    trail_step = _get_atr_step(symbol)

    if current_r >= BREAKEVEN_AT_R:
        if pos.type == mt5.ORDER_TYPE_BUY and sl < entry:
            new_sl = entry + 0.10
            print(f"[TRAIL] Position #{pos.ticket} breakeven SL: {new_sl:.2f}")
        elif pos.type == mt5.ORDER_TYPE_SELL and sl > entry:
            new_sl = entry - 0.10
            print(f"[TRAIL] Position #{pos.ticket} breakeven SL: {new_sl:.2f}")

    if current_r >= TRAIL_AT_R:
        if pos.type == mt5.ORDER_TYPE_BUY:
            ideal_sl = current_price - (original_risk * 0.5)
            if ideal_sl > new_sl + trail_step:
                new_sl = ideal_sl
                print(f"[TRAIL] Position #{pos.ticket} trail SL up: {new_sl:.2f}")
        elif pos.type == mt5.ORDER_TYPE_SELL:
            ideal_sl = current_price + (original_risk * 0.5)
            if ideal_sl < new_sl - trail_step:
                new_sl = ideal_sl
                print(f"[TRAIL] Position #{pos.ticket} trail SL down: {new_sl:.2f}")

    if round(new_sl, 2) == round(sl, 2):
        return

    request = {
        "action": mt5.TRADE_ACTION_SLTP,
        "position": pos.ticket,
        "symbol": symbol,
        "sl": round(new_sl, 2),
        "tp": tp,
    }
    result = mt5.order_send(request)
    if result and result.retcode == mt5.TRADE_RETCODE_DONE:
        print(f"[TRAIL] SL updated for #{pos.ticket}: {sl:.2f} -> {new_sl:.2f}")
    else:
        err = result.retcode if result else mt5.last_error()
        print(f"[TRAIL] SL update failed for #{pos.ticket}: {err}")


def _rate_value(rate, key):
    if isinstance(rate, dict):
        return rate[key]
    try:
        return rate[key]
    except (TypeError, KeyError, IndexError):
        return getattr(rate, key)


def _get_atr_step(symbol):
    rates = mt5.copy_rates_from_pos(symbol, mt5.TIMEFRAME_M5, 0, ATR_PERIOD + 2)
    if rates is None or len(rates) < ATR_PERIOD + 1:
        return TRAIL_STEP

    highs = [float(_rate_value(rate, "high")) for rate in rates]
    lows = [float(_rate_value(rate, "low")) for rate in rates]
    closes = [float(_rate_value(rate, "close")) for rate in rates]

    true_ranges = []
    for i in range(1, len(rates)):
        true_ranges.append(max(
            highs[i] - lows[i],
            abs(highs[i] - closes[i - 1]),
            abs(lows[i] - closes[i - 1]),
        ))

    if not true_ranges:
        return TRAIL_STEP

    atr = sum(true_ranges[-ATR_PERIOD:]) / min(len(true_ranges), ATR_PERIOD)
    return max(TRAIL_STEP, atr * TRAIL_STEP_ATR_MULT)
