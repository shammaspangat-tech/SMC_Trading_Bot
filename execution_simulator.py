"""
execution_simulator.py — SMC Bot FINAL
Realistic backtest order simulation for trade_generation.py.

Handles:
  - Gap-through SL/TP fills (bar opens beyond SL/TP → fills at open)
  - Spread applied on entry and exit
  - Slippage on SL/TP hits
  - Commission per trade
  - Max trades per day limit
  - Partial fill not modeled (retail account assumption)
"""
from __future__ import annotations

from dataclasses import dataclass, asdict
from typing import Optional
import numpy as np
import pandas as pd


@dataclass
class TradeOutcome:
    result:      str    # WIN | LOSS | UNRESOLVED
    pnl:         float  # net PnL in price points (not dollars)
    exit_price:  float
    exit_bar:    int    # index into df
    exit_reason: str    # TP_HIT | SL_HIT | SL_GAP | TP_GAP | EXPIRED | TRAILING


def simulate_trade(
    df:          pd.DataFrame,
    entry_bar:   int,
    direction:   str,          # BUY | SELL
    entry_price: float,
    sl:          float,
    tp:          float,
    lookahead:   int   = 50,
    spread:      float = 0.20,
    slippage:    float = 0.05,
    commission:  float = 0.00,
) -> TradeOutcome:
    """
    Simulates a single trade outcome bar-by-bar from entry_bar + 1.

    Gap logic:
      If the next bar's open already violates SL/TP, fill at that open
      (models overnight gaps, news spikes, fast markets).
    """
    for j in range(entry_bar + 1, min(entry_bar + 1 + lookahead, len(df))):
        o = float(df["open"].iloc[j])
        h = float(df["high"].iloc[j])
        l = float(df["low"].iloc[j])

        if direction == "BUY":
            # Gap through SL (opened below SL)
            if o <= sl:
                pnl = (o - entry_price) - commission
                return TradeOutcome("LOSS", pnl, o, j, "SL_GAP")
            # Gap through TP (opened above TP)
            if o >= tp:
                pnl = (o - entry_price) - commission
                return TradeOutcome("WIN", pnl, o, j, "TP_GAP")
            # Normal intrabar
            if l <= sl:
                fill = sl - slippage
                pnl  = (fill - entry_price) - commission
                return TradeOutcome("LOSS", pnl, fill, j, "SL_HIT")
            if h >= tp:
                fill = tp - slippage
                pnl  = (fill - entry_price) - commission
                return TradeOutcome("WIN", pnl, fill, j, "TP_HIT")

        else:  # SELL
            if o >= sl:
                pnl = (entry_price - o) - commission
                return TradeOutcome("LOSS", pnl, o, j, "SL_GAP")
            if o <= tp:
                pnl = (entry_price - o) - commission
                return TradeOutcome("WIN", pnl, o, j, "TP_GAP")
            if h >= sl:
                fill = sl + slippage
                pnl  = (entry_price - fill) - commission
                return TradeOutcome("LOSS", pnl, fill, j, "SL_HIT")
            if l <= tp:
                fill = tp + slippage
                pnl  = (entry_price - fill) - commission
                return TradeOutcome("WIN", pnl, fill, j, "TP_HIT")

    # Lookahead expired — exit at last bar's close
    last_idx   = min(entry_bar + lookahead, len(df) - 1)
    last_close = float(df["close"].iloc[last_idx])
    if direction == "BUY":
        exit_p = last_close - spread / 2 - slippage
        pnl    = (exit_p - entry_price) - commission
    else:
        exit_p = last_close + spread / 2 + slippage
        pnl    = (entry_price - exit_p) - commission
    return TradeOutcome("UNRESOLVED", pnl, exit_p, last_idx, "EXPIRED")


class DailyTradeTracker:
    """Enforces max_trades_per_day limit."""

    def __init__(self, max_per_day: int = 2):
        self.max_per_day = max_per_day
        self._counts: dict = {}

    def can_trade(self, ts) -> bool:
        day = pd.Timestamp(ts).date()
        return self._counts.get(day, 0) < self.max_per_day

    def record(self, ts) -> None:
        day = pd.Timestamp(ts).date()
        self._counts[day] = self._counts.get(day, 0) + 1

    def reset(self) -> None:
        self._counts.clear()
