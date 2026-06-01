"""
async_event_engine.py — SMC Bot FINAL
Simple synchronous event bus for bot pipeline stages.

Note from reference doc Section 7: async event buses can cause race conditions.
This implementation is deliberately SYNCHRONOUS — handlers run in registration order,
no threads, no asyncio. Use this for the trading bot main loop.

For async needs (e.g. logging to remote server): use a queue with a background thread,
not asyncio in the same thread as MT5 calls.
"""
from __future__ import annotations

import logging
from collections import defaultdict
from typing import Callable, Any

logger = logging.getLogger("smc_bot")


class EventEngine:
    """
    Synchronous event bus. Handlers are called in FIFO order.
    Thread-safe for reads; not safe for concurrent writes.

    Usage:
        engine = EventEngine()
        engine.register("SIGNAL", my_handler)
        engine.emit("SIGNAL", {"direction": "BUY", "regime": "TRENDING"})
    """

    def __init__(self):
        self._handlers: dict[str, list[Callable]] = defaultdict(list)

    def register(self, event_type: str, handler: Callable) -> None:
        """Register a handler for an event type."""
        if handler not in self._handlers[event_type]:
            self._handlers[event_type].append(handler)

    def unregister(self, event_type: str, handler: Callable) -> None:
        """Remove a handler."""
        if handler in self._handlers[event_type]:
            self._handlers[event_type].remove(handler)

    def emit(self, event_type: str, data: Any = None) -> None:
        """
        Emit an event. All registered handlers are called synchronously.
        Exceptions in handlers are caught and logged — they do not abort other handlers.
        """
        for handler in self._handlers.get(event_type, []):
            try:
                handler(data)
            except Exception as exc:
                logger.error(f"[EVENT] Handler {handler.__name__} failed on {event_type}: {exc}")

    def clear(self, event_type: str = None) -> None:
        """Clear handlers for one event type, or all if event_type is None."""
        if event_type:
            self._handlers.pop(event_type, None)
        else:
            self._handlers.clear()


# Standard event types used by the bot pipeline
class Events:
    TICK         = "TICK"          # new price tick received
    BAR_CLOSE    = "BAR_CLOSE"     # 5m bar closed
    SIGNAL       = "SIGNAL"        # strategy produced BULLSEYE signal
    TRADE_PLACED = "TRADE_PLACED"  # order sent to broker
    TRADE_CLOSED = "TRADE_CLOSED"  # position closed (WIN/LOSS)
    CB_TRIPPED   = "CB_TRIPPED"    # circuit breaker triggered
    REGIME_CHANGE= "REGIME_CHANGE" # market regime changed
    ERROR        = "ERROR"         # any error in pipeline


# Singleton instance
event_engine = EventEngine()
