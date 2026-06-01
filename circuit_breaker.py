"""
circuit_breaker.py — SMC Bot FINAL
BUG 3 FIX: circuit breaker was logging but not stopping trading.
  Old: main.py checked PnL and logged, but continued the signal loop.
  New: sticky CircuitBreaker class with tripped flag that blocks ALL trades.
       Resets at midnight UTC. Checked BEFORE any signal logic in main loop.
"""
from datetime import datetime, timezone
from typing import Optional


class CircuitBreaker:
    """
    Sticky circuit breaker. Once tripped, allow_trade() returns False
    for the rest of the trading day regardless of subsequent PnL recovery.

    Reset happens at midnight UTC (start of new trading day).
    """

    def __init__(self,
                 daily_loss_limit_pct: float   = 0.03,
                 max_consecutive_losses: int    = 4,
                 account_size: float            = 50_000.0):
        self.daily_loss_limit     = daily_loss_limit_pct * account_size
        self.max_consecutive_losses = max_consecutive_losses
        self.account_size         = account_size

        self._tripped: bool       = False
        self._trip_reason: str    = ""
        self._reset_date: Optional[object] = None  # datetime.date
        self._consecutive_losses: int = 0

    def _auto_reset_if_new_day(self) -> None:
        today = datetime.now(tz=timezone.utc).date()
        if self._reset_date != today:
            if self._tripped:
                print(f"[CB] New day {today} — circuit breaker reset.")
            self._tripped            = False
            self._trip_reason        = ""
            self._consecutive_losses = 0
            self._reset_date         = today

    def record_trade_result(self, pnl: float, daily_pnl: float) -> None:
        """Call after every closed trade."""
        self._auto_reset_if_new_day()
        if self._tripped:
            return

        if pnl < 0:
            self._consecutive_losses += 1
        else:
            self._consecutive_losses = 0

        # Check consecutive loss limit
        if self._consecutive_losses >= self.max_consecutive_losses:
            self._trip("CONSECUTIVE_LOSSES",
                       f"{self._consecutive_losses} consecutive losses in a row")
            return

        # Check daily loss limit
        if daily_pnl <= -self.daily_loss_limit:
            self._trip("DAILY_LOSS_LIMIT",
                       f"Daily PnL ${daily_pnl:.2f} hit limit ${-self.daily_loss_limit:.2f}")

    def check_daily_pnl(self, daily_pnl: float) -> None:
        """Call at start of each loop iteration as a safety net."""
        self._auto_reset_if_new_day()
        if not self._tripped and daily_pnl <= -self.daily_loss_limit:
            self._trip("DAILY_LOSS_LIMIT",
                       f"Daily PnL ${daily_pnl:.2f} hit limit ${-self.daily_loss_limit:.2f}")

    def allow_trade(self) -> bool:
        """Returns True only if safe to trade. Check BEFORE any signal logic."""
        self._auto_reset_if_new_day()
        return not self._tripped

    def _trip(self, reason_code: str, detail: str) -> None:
        self._tripped     = True
        self._trip_reason = f"{reason_code}: {detail}"
        print(f"[CB] CIRCUIT BREAKER TRIPPED — {self._trip_reason}")
        print(f"[CB] All trading suspended for the rest of today (UTC).")

    @property
    def tripped(self) -> bool:
        return self._tripped

    @property
    def reason(self) -> str:
        return self._trip_reason

    @property
    def consecutive_losses(self) -> int:
        return self._consecutive_losses

    def status(self) -> dict:
        return {
            "tripped":            self._tripped,
            "reason":             self._trip_reason,
            "consecutive_losses": self._consecutive_losses,
            "reset_date":         str(self._reset_date),
        }
