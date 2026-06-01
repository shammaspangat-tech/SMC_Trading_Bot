import MetaTrader5 as mt5

# Dry-run mode flag. When True, orders will not be sent to MT5.
DRY_RUN = False


def set_dry_run(flag: bool):
    global DRY_RUN
    DRY_RUN = bool(flag)


def execute_trade(symbol, direction, sl_price, tp_price, lot):
    """
    FIXED: Handles both BUY and SELL orders correctly.

    Args:
        symbol: e.g. 'XAUUSD'
        direction: 'BUY' or 'SELL'
        sl_price: stop loss price
        tp_price: take profit price
        lot: lot size from risk_management
    """

    # Dry-run: simulate order placement
    if DRY_RUN:
        print(f"[EXECUTE][DRY-RUN] Would place {direction} on {symbol} | SL: {sl_price} | TP: {tp_price} | Lot: {lot}")
        return True

    # Ensure symbol is available
    if not mt5.symbol_select(symbol, True):
        print(f"[EXECUTE] Failed to select {symbol}")
        return False

    tick = mt5.symbol_info_tick(symbol)
    if tick is None:
        print(f"[EXECUTE] Failed to get tick for {symbol}")
        return False

    # FIXED: Correct price and order type for each direction
    if direction == "BUY":
        order_type = mt5.ORDER_TYPE_BUY
        price = tick.ask  # Buy at ASK price
    elif direction == "SELL":
        order_type = mt5.ORDER_TYPE_SELL
        price = tick.bid  # Sell at BID price
    else:
        print(f"[EXECUTE] Unknown direction: {direction}")
        return False

    request = {
        "action": mt5.TRADE_ACTION_DEAL,
        "symbol": symbol,
        "volume": float(lot),
        "type": order_type,
        "price": price,
        "sl": sl_price,
        "tp": tp_price,
        "deviation": 20,
        "magic": 123456,
        "comment": f"SMC Bot {direction}",
        "type_time": mt5.ORDER_TIME_GTC,
        "type_filling": mt5.ORDER_FILLING_IOC,
    }

    result = mt5.order_send(request)

    if result is None:
        print(f"[EXECUTE] Order failed: {mt5.last_error()}")
        return False
    elif result.retcode != mt5.TRADE_RETCODE_DONE:
        print(f"[EXECUTE] Order failed. Retcode: {result.retcode} | "
              f"Comment: {result.comment}")
        return False
    else:
        print(f"[EXECUTE] ✅ {direction} order placed! "
              f"Price: {price} | SL: {sl_price} | TP: {tp_price} | Lot: {lot}")
        return True


def close_all_positions(symbol):
    """Emergency close all open positions for a symbol.

    In dry-run mode this will only log which positions would be closed.
    """
    positions = mt5.positions_get(symbol=symbol)
    if not positions:
        return

    for pos in positions:
        if DRY_RUN:
            print(f"[EXECUTE][DRY-RUN] Would close position #{pos.ticket} | Volume: {pos.volume}")
            continue

        tick = mt5.symbol_info_tick(symbol)
        close_type = mt5.ORDER_TYPE_SELL if pos.type == 0 else mt5.ORDER_TYPE_BUY
        price = tick.bid if pos.type == 0 else tick.ask

        request = {
            "action": mt5.TRADE_ACTION_DEAL,
            "symbol": symbol,
            "volume": pos.volume,
            "type": close_type,
            "position": pos.ticket,
            "price": price,
            "deviation": 20,
            "magic": 123456,
            "comment": "Emergency Close",
            "type_filling": mt5.ORDER_FILLING_IOC,
        }
        result = mt5.order_send(request)
        if result and result.retcode == mt5.TRADE_RETCODE_DONE:
            print(f"[EXECUTE] ✅ Closed position #{pos.ticket}")
        else:
            print(f"[EXECUTE] ❌ Failed to close #{pos.ticket}")