import csv
import os
from datetime import datetime, timezone

def _utcnow():
    return datetime.now(timezone.utc).replace(tzinfo=None)


LOG_FILE = "../trade_log.csv"
COLUMNS = [
    "date", "time", "symbol", "direction", "entry_price",
    "sl_price", "tp_price", "lot_size", "result",
    "profit_usd", "daily_pnl", "trade_count", "notes"
]


def _ensure_log_file():
    """Creates log file with headers if it doesn't exist."""
    if not os.path.exists(LOG_FILE):
        with open(LOG_FILE, "w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=COLUMNS)
            writer.writeheader()
        print(f"[LOG] Created log file: {LOG_FILE}")


def log_trade(symbol, direction, entry_price, sl_price, tp_price,
              lot_size, result="PLACED", profit_usd=0.0,
              daily_pnl=0.0, trade_count=0, notes=""):
    """
    Logs a trade to CSV file.

    Args:
        result: 'PLACED', 'WIN', 'LOSS', 'BREAKEVEN', 'ERROR'
    """
    _ensure_log_file()

    now = _utcnow()
    row = {
        "date":         now.strftime("%Y-%m-%d"),
        "time":         now.strftime("%H:%M:%S"),
        "symbol":       symbol,
        "direction":    direction,
        "entry_price":  round(entry_price, 5),
        "sl_price":     round(sl_price, 5),
        "tp_price":     round(tp_price, 5),
        "lot_size":     lot_size,
        "result":       result,
        "profit_usd":   round(profit_usd, 2),
        "daily_pnl":    round(daily_pnl, 2),
        "trade_count":  trade_count,
        "notes":        notes
    }

    try:
        with open(LOG_FILE, "a", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=COLUMNS)
            writer.writerow(row)
        print(f"[LOG] ✅ Trade logged: {direction} {symbol} @ {entry_price:.2f} | {result}")
    except Exception as e:
        print(f"[LOG] ❌ Failed to log trade: {e}")


def log_event(message):
    """Logs a general bot event (limit hit, session start, error etc.)."""
    _ensure_log_file()

    now = _utcnow()
    row = {
        "date":         now.strftime("%Y-%m-%d"),
        "time":         now.strftime("%H:%M:%S"),
        "symbol":       "-",
        "direction":    "EVENT",
        "entry_price":  0,
        "sl_price":     0,
        "tp_price":     0,
        "lot_size":     0,
        "result":       "INFO",
        "profit_usd":   0,
        "daily_pnl":    0,
        "trade_count":  0,
        "notes":        message
    }

    try:
        with open(LOG_FILE, "a", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=COLUMNS)
            writer.writerow(row)
    except Exception as e:
        print(f"[LOG] ❌ Failed to log event: {e}")


def print_daily_summary(daily_pnl, trade_count, drawdown):
    """Prints and logs end-of-day summary."""
    summary = (
        f"Daily summary | PnL: ${daily_pnl:.2f} | "
        f"Trades: {trade_count} | Drawdown: ${drawdown:.2f}"
    )
    print(f"[LOG] 📊 {summary}")
    log_event(summary)