import MetaTrader5 as mt5

try:
    from config_loader import load_config
except ImportError:
    load_config = None


# ─── FIXED RISK SETTINGS ───────────────────────────────────────────────────────
RISK_PERCENT = 0.003
MIN_LOT      = 0.01
MAX_LOT      = 10.0


def get_risk_percent():
    if load_config is None:
        return RISK_PERCENT
    try:
        return float(load_config().get("risk", {}).get("risk_percent", RISK_PERCENT))
    except Exception:
        return RISK_PERCENT


def get_account_balance():
    """Returns current account balance."""
    account = mt5.account_info()
    if account is None:
        print("Error: Could not get account info.")
        return 0.0
    return account.balance


def calculate_lot_size(symbol, sl_distance_price, risk_percent_override=None):
    """
    Calculates lot size using 1% risk of live account balance.

    Formula:
        risk_amount  = balance * 1%
        sl_in_points = sl_distance_price / point
        lot          = risk_amount / (sl_in_points * tick_value)

    Args:
        symbol            : e.g. 'XAUUSD'
        sl_distance_price : SL distance in price units (e.g. 1.50 for $1.50 on Gold)

    Returns:
        float: lot size clamped between MIN_LOT and MAX_LOT

    NOTE: requires mt5.symbol_info(symbol) to return an object with .point and
    .trade_tick_value. The canonical mt5_mock.py implements this for dry-run.
    The old MetaTrader5.py mock did NOT — it has been deleted; use mt5_mock.py.
    """
    if sl_distance_price <= 0:
        print("Warning: SL distance is 0 or negative. Using min lot.")
        return MIN_LOT

    balance = get_account_balance()
    if balance <= 0:
        return MIN_LOT

    risk_percent = float(risk_percent_override) if risk_percent_override is not None else get_risk_percent()
    risk_amount = balance * risk_percent

    symbol_info = mt5.symbol_info(symbol)
    if symbol_info is None:
        print(f"Warning: Could not get symbol_info for {symbol}. Using min lot.")
        return MIN_LOT

    point          = symbol_info.point
    tick_size      = getattr(symbol_info, "trade_tick_size", point) or point
    tick_value     = symbol_info.trade_tick_value
    sl_in_ticks    = sl_distance_price / tick_size

    if sl_in_ticks <= 0 or tick_value <= 0:
        print("Warning: Invalid symbol tick settings. Using min lot.")
        return MIN_LOT

    lot = risk_amount / (sl_in_ticks * tick_value)
    volume_min = getattr(symbol_info, "volume_min", MIN_LOT) or MIN_LOT
    volume_max = getattr(symbol_info, "volume_max", MAX_LOT) or MAX_LOT
    volume_step = getattr(symbol_info, "volume_step", 0.01) or 0.01

    lot = max(volume_min, min(lot, volume_max, MAX_LOT))
    lot = round(lot / volume_step) * volume_step
    lot = round(max(MIN_LOT, lot), 2)

    print(f"[RISK] Balance: ${balance:.2f} | Risk: {risk_percent:.2%} (${risk_amount:.2f}) | "
          f"SL: {sl_distance_price:.2f} pts | Lot: {lot}")

    return lot
