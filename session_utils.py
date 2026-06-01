"""
session_utils.py — SMC Bot FINAL
Session detection utilities for XAUUSD trading.
Used by validate_simple_strategy.py and trade_generation.py.

Sessions (UTC):
  Asia    : 00:00 – 07:00
  London  : 07:00 – 12:00
  NewYork : 12:00 – 21:00
  Off     : 21:00 – 24:00
"""
from datetime import datetime, timezone
from typing import Optional
import pandas as pd


# Session boundaries in UTC hours
SESSION_MAP = {
    "Asia":    (0,  7),
    "London":  (7,  12),
    "NewYork": (12, 21),
    "Off":     (21, 24),
}

# Performance notes from backtest analysis
SESSION_WIN_RATES = {
    "London":  0.30,   # positive equity
    "Asia":    0.34,   # small sample
    "NewYork": 0.14,   # negative equity — avoid
    "Off":     0.67,   # only 6 trades — noise
}


def session_name(ts) -> str:
    """
    Returns the trading session name for a given timestamp.
    Accepts datetime, pd.Timestamp, or string.

    >>> session_name("2026-05-05 08:30:00")
    'London'
    >>> session_name("2026-05-05 14:00:00")
    'NewYork'
    """
    if isinstance(ts, str):
        ts = pd.Timestamp(ts)
    elif isinstance(ts, datetime):
        ts = pd.Timestamp(ts)

    hour = ts.hour
    for name, (start, end) in SESSION_MAP.items():
        if start <= hour < end:
            return name
    return "Off"


def is_in_session(ts, allowed_sessions: list) -> bool:
    """Returns True if ts falls within any of the allowed session names."""
    return session_name(ts) in allowed_sessions


def is_london(ts) -> bool:
    return session_name(ts) == "London"


def is_asia(ts) -> bool:
    return session_name(ts) == "Asia"


def is_new_york(ts) -> bool:
    return session_name(ts) == "NewYork"


def get_session_hours(name: str) -> Optional[tuple]:
    return SESSION_MAP.get(name)


def is_trading_hours(server_dt: datetime, allowed: list = None) -> bool:
    """
    Returns True if server_dt is within allowed trading hours.
    Blocks weekends and Friday after 21:00 UTC.

    Args:
        server_dt: timezone-aware datetime
        allowed: list of session names, e.g. ['London']. Default: ['London']
    """
    allowed = allowed or ["London"]
    if server_dt.weekday() == 4 and server_dt.hour >= 21:
        return False
    if server_dt.weekday() in (5, 6):
        return False
    return session_name(server_dt) in allowed


def add_session_column(df: pd.DataFrame, time_col: str = "time") -> pd.DataFrame:
    """Adds a 'session' column to a DataFrame."""
    df = df.copy()
    df["session"] = pd.to_datetime(df[time_col]).apply(session_name)
    return df
