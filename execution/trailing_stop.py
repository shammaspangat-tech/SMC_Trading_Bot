"""
execution/trailing_stop.py — SMC Bot FINAL
Upgrades:
  - Partial close at 1R: closes 50% of position, lets remainder run to 2R
  - Earlier breakeven at 0.8R (was 1.0R)
  - Tighter ATR-based trail step
  - Config-driven (reads from config.yaml)
"""
import MetaTrader5 as mt5
import pandas as pd

try:
    from config_loader import load_config
    _cfg = load_config()
    _ts  = _cfg.get("trailing_stop", {})
    BREAKEVEN_AT_R  = float(_ts.get("breakeven_at_r",   0.8))
    TRAIL_AT_R      = float(_ts.get("trail_at_r",       1.5))
    TRAIL_STEP      = float(_ts.get("trail_step",        0.30))
    TRAIL_ATR_MULT  = float(_ts.get("trail_atr_mult",    0.10))
    PARTIAL_R       = float(_ts.get("partial_close_at_r", 1.0))
    PARTIAL_PCT     = float(_ts.get("partial_close_pct",  0.5))
except Exception:
    BREAKEVEN_AT_R  = 0.8
    TRAIL_AT_R      = 1.5
    TRAIL_STEP      = 0.30
    TRAIL_ATR_MULT  = 0.10
    PARTIAL_R       = 1.0
    PARTIAL_PCT     = 0.5

ATR_PERIOD  = 14
MIN_TRAIL   = 0.20


def manage_trailing_stop(symbol, candle_count=100):
    positions = mt5.positions_get(symbol=symbol)
    if not positions:
        return
    rates = mt5.copy_rates_from_pos(symbol, mt5.TIMEFRAME_M5, 0, candle_count)
    df = None
    if rates is not None and len(rates) >= ATR_PERIOD + 2:
        df = pd.DataFrame(rates)
        df["time"] = pd.to_datetime(df["time"], unit="s")
    for pos in positions:
        try:
            _update_position(pos, symbol, df)
        except Exception as exc:
            print(f"[TRAIL] Error #{pos.ticket}: {exc}")


def _update_position(pos, symbol, df):
    tick = mt5.symbol_info_tick(symbol)
    if not tick:
        return

    entry   = pos.price_open
    sl      = pos.sl
    tp      = pos.tp
    is_buy  = (pos.type == mt5.ORDER_TYPE_BUY)

    if sl == 0:
        return

    original_risk = abs(entry - sl)
    if original_risk <= 0:
        return

    current_price = tick.bid if is_buy else tick.ask
    current_r = (
        (current_price - entry) / original_risk if is_buy
        else (entry - current_price) / original_risk
    )

    # ── PARTIAL CLOSE AT 1R ───────────────────────────────────────────────
    if current_r >= PARTIAL_R and "PARTIAL" not in (pos.comment or ""):
        _try_partial_close(pos, symbol, PARTIAL_PCT)

    # ── BREAKEVEN ─────────────────────────────────────────────────────────
    new_sl    = sl
    trail_step = _get_atr_step(df)

    if current_r >= BREAKEVEN_AT_R:
        if is_buy and sl < entry:
            new_sl = entry + 0.10
            print(f"[TRAIL] #{pos.ticket} → breakeven {new_sl:.2f}")
        elif not is_buy and sl > entry:
            new_sl = entry - 0.10
            print(f"[TRAIL] #{pos.ticket} → breakeven {new_sl:.2f}")

    # ── ACTIVE TRAIL ──────────────────────────────────────────────────────
    if current_r >= TRAIL_AT_R:
        if is_buy:
            ideal_sl = current_price - (original_risk * 0.5)
            if ideal_sl > new_sl + trail_step:
                new_sl = ideal_sl
                print(f"[TRAIL] #{pos.ticket} trail ↑ {new_sl:.2f}")
        else:
            ideal_sl = current_price + (original_risk * 0.5)
            if ideal_sl < new_sl - trail_step:
                new_sl = ideal_sl
                print(f"[TRAIL] #{pos.ticket} trail ↓ {new_sl:.2f}")

    if round(new_sl, 2) == round(sl, 2):
        return

    result = mt5.order_send({
        "action":   mt5.TRADE_ACTION_SLTP,
        "position": pos.ticket,
        "symbol":   symbol,
        "sl":       round(new_sl, 2),
        "tp":       tp,
    })
    if result and result.retcode == mt5.TRADE_RETCODE_DONE:
        print(f"[TRAIL] SL updated #{pos.ticket}: {sl:.2f} → {new_sl:.2f}")
    else:
        err = result.retcode if result else mt5.last_error()
        print(f"[TRAIL] SL FAILED #{pos.ticket}: {err}")


def _try_partial_close(pos, symbol, close_pct):
    close_vol = round(pos.volume * close_pct, 2)
    if close_vol < 0.01:
        return
    tick = mt5.symbol_info_tick(symbol)
    if not tick:
        return
    price = tick.bid if pos.type == mt5.ORDER_TYPE_BUY else tick.ask
    result = mt5.order_send({
        "action":   mt5.TRADE_ACTION_DEAL,
        "position": pos.ticket,
        "symbol":   symbol,
        "volume":   close_vol,
        "type":     mt5.ORDER_TYPE_SELL if pos.type == mt5.ORDER_TYPE_BUY else mt5.ORDER_TYPE_BUY,
        "price":    price,
        "comment":  "PARTIAL_1R",
    })
    if result and result.retcode == mt5.TRADE_RETCODE_DONE:
        print(f"[TRAIL] #{pos.ticket} partial close {close_vol} @ {price:.2f}")
    else:
        err = result.retcode if result else mt5.last_error()
        print(f"[TRAIL] #{pos.ticket} partial close FAILED: {err}")


def _get_atr_step(df):
    if df is None or len(df) < ATR_PERIOD + 1:
        return MIN_TRAIL
    h = df["high"].astype(float).values
    l = df["low"].astype(float).values
    c = df["close"].astype(float).values
    trs = [max(h[i]-l[i], abs(h[i]-c[i-1]), abs(l[i]-c[i-1])) for i in range(1, len(df))]
    atr = sum(trs[-ATR_PERIOD:]) / min(len(trs), ATR_PERIOD)
    return max(MIN_TRAIL, atr * TRAIL_ATR_MULT)
