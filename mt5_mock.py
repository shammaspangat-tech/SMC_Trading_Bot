from collections import namedtuple
from datetime import datetime, timezone


TIMEFRAME_M5 = 5

TRADE_ACTION_DEAL = 1
TRADE_ACTION_SLTP = 2
TRADE_RETCODE_DONE = 10009

ORDER_TYPE_BUY = 0
ORDER_TYPE_SELL = 1
ORDER_TIME_GTC = 0
ORDER_FILLING_IOC = 1

POSITION_TYPE_BUY = 0
POSITION_TYPE_SELL = 1

Tick = namedtuple("Tick", "time bid ask")
AccountInfo = namedtuple("AccountInfo", "balance equity")
SymbolInfo = namedtuple("SymbolInfo", "point trade_tick_size trade_tick_value volume_min volume_max volume_step")
OrderResult = namedtuple("OrderResult", "retcode comment")
Position = namedtuple("Position", "ticket symbol type volume price_open sl tp")
Deal = namedtuple("Deal", "entry profit")

_positions = []
_last_error = (0, "OK")
_next_ticket = 1
_mock_price = 2350.0
_mock_time = datetime.now(timezone.utc)


def initialize():
    return True


def shutdown():
    return True


def last_error():
    return _last_error


def account_info():
    return AccountInfo(balance=50000.0, equity=50000.0)


def symbol_select(symbol, enable=True):
    return True


def symbol_info(symbol):
    return SymbolInfo(point=0.01, trade_tick_size=0.01, trade_tick_value=1.0, volume_min=0.01, volume_max=10.0, volume_step=0.01)


def symbol_info_tick(symbol):
    now = int(datetime.now(timezone.utc).timestamp())
    return Tick(time=now, bid=_mock_price - 0.05, ask=_mock_price + 0.05)


def copy_rates_from_pos(symbol, timeframe, start_pos, count):
    return []


def positions_total():
    return len(_positions)


def positions_get(symbol=None):
    if symbol is None:
        return list(_positions)
    return [p for p in _positions if p.symbol == symbol]


def history_deals_get(start, end):
    return []


def order_send(request):
    global _next_ticket

    action = request.get("action")
    if action == TRADE_ACTION_SLTP:
        ticket = request.get("position")
        for idx, pos in enumerate(_positions):
            if pos.ticket == ticket:
                _positions[idx] = pos._replace(sl=request.get("sl", pos.sl), tp=request.get("tp", pos.tp))
                return OrderResult(TRADE_RETCODE_DONE, "Mock SL/TP updated")
        return OrderResult(10013, "Mock position not found")

    if action == TRADE_ACTION_DEAL:
        order_type = request.get("type")
        position_ticket = request.get("position")
        if position_ticket is not None:
            _positions[:] = [p for p in _positions if p.ticket != position_ticket]
            return OrderResult(TRADE_RETCODE_DONE, "Mock position closed")

        ticket = _next_ticket
        _next_ticket += 1
        _positions.append(Position(
            ticket=ticket,
            symbol=request.get("symbol"),
            type=order_type,
            volume=request.get("volume", 0.0),
            price_open=request.get("price", _mock_price),
            sl=request.get("sl", 0.0),
            tp=request.get("tp", 0.0),
        ))
        return OrderResult(TRADE_RETCODE_DONE, "Mock order placed")

    return OrderResult(10013, "Unsupported mock action")
