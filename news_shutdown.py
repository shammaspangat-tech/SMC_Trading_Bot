from datetime import timedelta

import news_filter


class NewsShutdownEngine:
    def __init__(self, config=None):
        self.config = config or {}
        self.enabled = bool(self.config.get("enabled", True))
        self.buffer_minutes = int(self.config.get("buffer_minutes", getattr(news_filter, "NEWS_BUFFER_MINUTES", 15)))
        self.fail_closed = bool(self.config.get("fail_closed", getattr(news_filter, "NEWS_FAIL_CLOSED", True)))

    def check(self, current_dt=None):
        if not self.enabled:
            return {"allowed": True, "shutdown": False, "reason": "NEWS_ENGINE_DISABLED", "event_time": None}

        check_dt = current_dt.replace(tzinfo=None) if current_dt is not None else None
        old_buffer = getattr(news_filter, "NEWS_BUFFER_MINUTES", self.buffer_minutes)
        old_fail_closed = getattr(news_filter, "NEWS_FAIL_CLOSED", self.fail_closed)
        news_filter.NEWS_BUFFER_MINUTES = self.buffer_minutes
        news_filter.NEWS_FAIL_CLOSED = self.fail_closed
        try:
            shutdown = news_filter.is_news_time(check_dt)
        finally:
            news_filter.NEWS_BUFFER_MINUTES = old_buffer
            news_filter.NEWS_FAIL_CLOSED = old_fail_closed

        reason = "HIGH_IMPACT_NEWS_BLACKOUT" if shutdown else "OK"
        event_time = None
        events = getattr(news_filter.is_news_time, "_cache_events", None)
        if events and check_dt is not None:
            buffer = timedelta(minutes=self.buffer_minutes)
            for event in events:
                if abs((check_dt - event).total_seconds()) <= buffer.total_seconds():
                    event_time = event
                    break

        return {"allowed": not shutdown, "shutdown": shutdown, "reason": reason, "event_time": event_time}
