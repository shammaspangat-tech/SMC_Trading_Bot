from collections import deque


class SpreadSpikeProtector:
    def __init__(self, max_spread=0.0, spike_multiplier=2.5, lookback=30,
                 cooldown_bars=3, min_samples=10):
        self.max_spread = float(max_spread or 0.0)
        self.spike_multiplier = float(spike_multiplier or 2.5)
        self.lookback = int(lookback or 30)
        self.cooldown_bars = int(cooldown_bars or 3)
        self.min_samples = int(min_samples or 10)
        self.spreads = deque(maxlen=self.lookback)
        self.cooldown_remaining = 0

    def check(self, spread):
        spread = float(spread)
        median = None
        if len(self.spreads) >= self.min_samples:
            ordered = sorted(self.spreads)
            median = ordered[len(ordered) // 2]

        hard_block = self.max_spread > 0 and spread > self.max_spread
        spike_block = median is not None and median > 0 and spread > median * self.spike_multiplier
        if hard_block or spike_block:
            self.cooldown_remaining = self.cooldown_bars

        if self.cooldown_remaining > 0:
            self.cooldown_remaining -= 1
            allowed = False
        else:
            allowed = True

        self.spreads.append(spread)
        return {
            "allowed": allowed,
            "spread": spread,
            "median_spread": median,
            "hard_block": hard_block,
            "spike_block": spike_block,
            "cooldown_remaining": self.cooldown_remaining,
            "reason": "OK" if allowed else ("SPREAD_TOO_WIDE" if hard_block else "SPREAD_SPIKE"),
        }
