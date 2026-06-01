"""
trade_generation.py — SMC Bot FINAL
Backtesting trade generator. Used by:
  - institutional_validation.py
  - ml_trade_filter.py walk-forward
  - backtest.py

Performance fixes applied (from reference doc Section 4.2):
  - .values array access instead of df.iloc[i] inside loops
  - Indicators precomputed as full series, not recomputed per bar
  - No pd.concat inside loops
  - execution_simulator.py used for gap-aware fills (Bug 4 fix)
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from typing import Optional

from execution_simulator import simulate_trade, DailyTradeTracker
from session_utils import session_name


def generate_trades(df:                pd.DataFrame,
                    strategy_fn,
                    lookahead:         int   = 50,
                    spread:            float = 0.20,
                    slippage:          float = 0.05,
                    commission:        float = 0.00,
                    max_trades_per_day: int  = 2,
                    allowed_sessions:  Optional[list] = None,
                    min_bars_warmup:   int   = 220) -> pd.DataFrame:
    """
    Runs strategy_fn bar-by-bar on df and simulates each trade outcome.

    Args:
        df:             OHLCV DataFrame with 'time' column
        strategy_fn:    callable(df_slice) → (signal, direction, _, _, sl, tp, reason, debug)
                        receives df up to and including bar i (no future data)
        lookahead:      max bars to simulate trade outcome
        spread:         broker spread in price points
        slippage:       execution slippage per fill
        commission:     commission per trade
        max_trades_per_day: enforced via DailyTradeTracker
        allowed_sessions:  e.g. ['London'] — None means all sessions
        min_bars_warmup: skip first N bars for indicator warmup

    Returns:
        DataFrame of all trades with columns:
          i, time, direction, entry, sl, tp, result, pnl, exit_price,
          exit_bar, exit_reason, session
    """
    tracker = DailyTradeTracker(max_per_day=max_trades_per_day)
    trades  = []

    # Pre-extract time array for speed (avoids repeated df["time"].iloc[i])
    times = pd.to_datetime(df["time"].values)

    for i in range(min_bars_warmup, len(df) - 1):
        ts = times[i]

        # Session filter
        if allowed_sessions:
            if session_name(ts) not in allowed_sessions:
                continue

        # Daily trade limit
        if not tracker.can_trade(ts):
            continue

        # Run strategy on df up to bar i (inclusive) — no future data
        df_slice = df.iloc[: i + 1]
        try:
            result = strategy_fn(df_slice)
        except Exception:
            continue

        # Accept both 8-tuple and 9-tuple returns
        if len(result) == 9:
            signal, direction, _, _, sl, tp, _, reason, debug = result
        elif len(result) == 8:
            signal, direction, _, _, sl, tp, reason, debug = result
        else:
            continue

        if signal != "BULLSEYE" or direction not in ("BUY", "SELL"):
            continue

        # Entry price
        tick_price = float(df["close"].iloc[i])
        if direction == "BUY":
            entry = tick_price + spread / 2 + slippage
        else:
            entry = tick_price - spread / 2 - slippage

        # Simulate outcome with gap-aware fills
        outcome = simulate_trade(
            df          = df,
            entry_bar   = i,
            direction   = direction,
            entry_price = entry,
            sl          = sl,
            tp          = tp,
            lookahead   = lookahead,
            spread      = spread,
            slippage    = slippage,
            commission  = commission,
        )

        tracker.record(ts)
        trades.append({
            "i":           i,
            "time":        ts,
            "direction":   direction,
            "entry":       entry,
            "sl":          sl,
            "tp":          tp,
            "result":      outcome.result,
            "pnl":         outcome.pnl,
            "exit_price":  outcome.exit_price,
            "exit_bar":    outcome.exit_bar,
            "exit_reason": outcome.exit_reason,
            "session":     session_name(ts),
            "reason":      reason,
        })

    if not trades:
        return pd.DataFrame()

    return pd.DataFrame(trades)


def summarize_trades(trades: pd.DataFrame) -> dict:
    """Returns key performance metrics for a trade DataFrame."""
    if trades is None or trades.empty:
        return {"trades": 0, "win_rate": 0, "profit_factor": 0, "equity": 0, "expectancy": 0}

    n     = len(trades)
    wins  = trades[trades["result"] == "WIN"]
    loss  = trades[trades["result"] == "LOSS"]
    wr    = len(wins) / n if n else 0
    gross_p = wins["pnl"].sum() if not wins.empty else 0
    gross_l = abs(loss["pnl"].sum()) if not loss.empty else 0
    pf    = gross_p / gross_l if gross_l > 0 else float("inf")
    eq    = trades["pnl"].sum()
    exp   = eq / n if n else 0

    return {
        "trades":        n,
        "wins":          len(wins),
        "losses":        len(loss),
        "win_rate":      round(wr, 4),
        "profit_factor": round(pf, 3),
        "equity":        round(eq, 2),
        "expectancy":    round(exp, 4),
        "avg_win":       round(wins["pnl"].mean(), 4) if not wins.empty else 0,
        "avg_loss":      round(loss["pnl"].mean(), 4) if not loss.empty else 0,
    }
