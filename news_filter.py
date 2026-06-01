import urllib.request
import json
from datetime import datetime, timedelta, timezone

def _utcnow():
    return datetime.now(timezone.utc).replace(tzinfo=None)


# How many minutes before/after news to avoid trading
NEWS_BUFFER_MINUTES = 15
NEWS_FAIL_CLOSED = True


def get_news_events():
    """
    Fetches today's high-impact news from ForexFactory JSON feed.
    Returns list of datetime objects for high-impact USD/XAU events.
    """
    try:
        url = "https://nfs.faireconomy.media/ff_calendar_thisweek.json"
        req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
        with urllib.request.urlopen(req, timeout=5) as response:
            data = json.loads(response.read().decode())

        today = _utcnow().date()
        high_impact_times = []

        for event in data:
            # Only care about high impact USD or Gold events
            if event.get("impact") != "High":
                continue
            if event.get("currency") not in ("USD", "XAU"):
                continue

            try:
                event_dt = datetime.strptime(event["date"], "%Y-%m-%dT%H:%M:%S%z")
                event_dt_utc = event_dt.replace(tzinfo=None)  # strip tz, treat as UTC
                if event_dt_utc.date() == today:
                    high_impact_times.append(event_dt_utc)
            except Exception:
                continue

        return high_impact_times

    except Exception as e:
        print(f"[NEWS] Warning: Could not fetch news feed: {e}")
        return None


def is_news_time(current_dt=None):
    """
    Returns True if we are within NEWS_BUFFER_MINUTES of a high-impact event.
    Safe to call every loop — caches results for 10 minutes.
    """
    if current_dt is None:
        current_dt = _utcnow()

    # Use cached result if fresh enough
    if hasattr(is_news_time, "_cache_time") and hasattr(is_news_time, "_cache_events"):
        cache_age = (current_dt - is_news_time._cache_time).total_seconds()
        if cache_age < 600:  # Refresh every 10 minutes
            events = is_news_time._cache_events
        else:
            events = get_news_events()
            is_news_time._cache_time = current_dt
            is_news_time._cache_events = events
    else:
        events = get_news_events()
        is_news_time._cache_time = current_dt
        is_news_time._cache_events = events

    if events is None:
        if NEWS_FAIL_CLOSED:
            print("[NEWS] Calendar unavailable - blocking new entries until feed recovers.")
            return True
        return False

    buffer = timedelta(minutes=NEWS_BUFFER_MINUTES)

    for event_dt in events:
        if abs((current_dt - event_dt).total_seconds()) <= buffer.total_seconds():
            print(f"[NEWS] ⚠️  High-impact news at {event_dt.strftime('%H:%M')} UTC — skipping trade.")
            return True

    return False
