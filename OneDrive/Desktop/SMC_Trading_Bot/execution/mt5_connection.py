"""
execution/mt5_connection.py
===========================
MT5 reconnect logic + duplicate order guard.
Fixes the "Live operational: 5/10" gap.

Usage in main.py:
    from execution.mt5_connection import MT5Connection, DuplicateOrderGuard
    conn  = MT5Connection(config)
    guard = DuplicateOrderGuard(cooldown_seconds=120)

    # In loop:
    if not conn.ensure_connected():
        time.sleep(30); continue

    # Before placing order:
    if guard.is_duplicate(symbol, direction, entry_price):
        continue
    guard.record(symbol, direction, entry_price)
"""

import time
import hashlib
from datetime import datetime, timedelta

try:
    import MetaTrader5 as mt5
except ImportError:
    mt5 = None


class MT5Connection:
    """Auto-reconnecting MT5 wrapper with exponential backoff."""

    MAX_RETRIES   = 5
    BASE_DELAY    = 5      # seconds
    MAX_DELAY     = 120    # seconds

    def __init__(self, config=None):
        self.config        = config or {}
        self._connected    = False
        self._fail_count   = 0
        self._last_attempt = None

    def ensure_connected(self):
        """
        Returns True if MT5 is connected and healthy.
        Attempts reconnect with exponential backoff if not.
        """
        if mt5 is None:
            return True  # dry-run / mock mode

        # Quick health check
        if self._connected:
            info = mt5.terminal_info()
            if info is not None and info.connected:
                self._fail_count = 0
                return True
            print("[MT5] Connection lost — attempting reconnect…")
            self._connected = False

        # Backoff: don't hammer reconnect
        if self._last_attempt is not None:
            delay = min(self.BASE_DELAY * (2 ** self._fail_count), self.MAX_DELAY)
            elapsed = (datetime.now() - self._last_attempt).total_seconds()
            if elapsed < delay:
                return False

        self._last_attempt = datetime.now()

        for attempt in range(1, self.MAX_RETRIES + 1):
            print(f"[MT5] Reconnect attempt {attempt}/{self.MAX_RETRIES}…")
            try:
                mt5.shutdown()
            except Exception:
                pass
            time.sleep(2)
            if mt5.initialize():
                print("[MT5] ✅ Reconnected successfully.")
                self._connected  = True
                self._fail_count = 0
                return True
            self._fail_count += 1
            time.sleep(self.BASE_DELAY * attempt)

        print(f"[MT5] ❌ All {self.MAX_RETRIES} reconnect attempts failed.")
        return False

    def shutdown(self):
        if mt5 is not None:
            mt5.shutdown()
        self._connected = False


class DuplicateOrderGuard:
    """
    Prevents placing the same order twice within a cooldown window.
    Triggered when: same symbol + direction + price within 5 points.
    """

    def __init__(self, cooldown_seconds=120, price_tolerance=5.0):
        self.cooldown_seconds = cooldown_seconds
        self.price_tolerance  = price_tolerance
        self._recent: dict    = {}  # key → timestamp

    def _make_key(self, symbol, direction, entry_price):
        # Round to nearest price_tolerance bucket so near-identical prices match
        bucket = round(float(entry_price) / self.price_tolerance) * self.price_tolerance
        raw    = f"{symbol}:{direction}:{bucket:.1f}"
        return hashlib.md5(raw.encode()).hexdigest()[:12]

    def is_duplicate(self, symbol, direction, entry_price):
        """Returns True if this order looks like a duplicate."""
        key = self._make_key(symbol, direction, entry_price)
        last = self._recent.get(key)
        if last is None:
            return False
        elapsed = (datetime.now() - last).total_seconds()
        if elapsed < self.cooldown_seconds:
            print(f"[GUARD] Duplicate order blocked: {direction} {symbol} @ {entry_price:.2f} "
                  f"(last placed {elapsed:.0f}s ago, cooldown={self.cooldown_seconds}s)")
            return True
        return False

    def record(self, symbol, direction, entry_price):
        """Call after successfully placing an order."""
        key = self._make_key(symbol, direction, entry_price)
        self._recent[key] = datetime.now()
        # Prune old entries
        cutoff = datetime.now() - timedelta(seconds=self.cooldown_seconds * 2)
        self._recent = {k: v for k, v in self._recent.items() if v > cutoff}

    def clear(self):
        self._recent.clear()
