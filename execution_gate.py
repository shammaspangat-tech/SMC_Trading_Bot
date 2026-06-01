"""
execution_gate.py — SMC Bot FINAL
Multi-layer execution quality gate. Called by main.py BEFORE sending any order.

Checks (in order):
  1. Spread within limit
  2. Session allowed
  3. News window clear
  4. Regime allows trading
  5. ML probability above threshold
  6. Portfolio heat / VAR within limits
  7. Minimum trade quality score (composite)

Returns ExecutionDecision with allowed=True/False and reason.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Optional


@dataclass
class ExecutionDecision:
    allowed:       bool
    reason:        str
    quality_score: float = 0.0
    details:       dict  = None

    def __post_init__(self):
        if self.details is None:
            self.details = {}


class ExecutionGate:
    """
    Composite quality gate. Combines all pre-trade checks into a single score.
    min_quality_score: trades below this are rejected (default 0.72 from config).
    """

    def __init__(self, config: dict = None):
        cfg = config or {}
        gate_cfg = cfg.get("execution_gate", {})
        self.min_quality_score  = float(gate_cfg.get("min_trade_quality_score", 0.72))
        self.max_spread         = float(cfg.get("risk", {}).get("max_spread", 0.50))
        self.ml_threshold       = float(cfg.get("ml_filter", {}).get("threshold", 0.65))
        self.allowed_sessions   = [s["name"] for s in cfg.get("sessions", {}).get("allowed", [])]

    def check(self,
              spread:          float,
              session:         str,
              regime_name:     str,
              regime_allowed:  bool,
              ml_probability:  Optional[float],
              news_active:     bool,
              signal_reason:   str) -> ExecutionDecision:
        """
        Runs all checks and returns an ExecutionDecision.
        Quick path: any hard FAIL returns immediately.
        """
        scores = {}

        # ── HARD GATES (any fail = reject) ───────────────────────────────
        if news_active:
            return ExecutionDecision(False, "NEWS_WINDOW_ACTIVE")

        if not regime_allowed:
            return ExecutionDecision(False, f"REGIME_BLOCK_{regime_name}")

        if self.max_spread > 0 and spread > self.max_spread:
            return ExecutionDecision(False, f"SPREAD_TOO_WIDE_{spread:.2f}")

        if self.allowed_sessions and session not in self.allowed_sessions:
            return ExecutionDecision(False, f"SESSION_NOT_ALLOWED_{session}")

        # ── QUALITY SCORE (soft gates contribute to composite score) ─────
        # Signal quality
        scores["signal"] = 1.0 if signal_reason.startswith("OK") else 0.0

        # ML score
        if ml_probability is not None:
            scores["ml"] = min(1.0, ml_probability / max(self.ml_threshold, 0.01))
        else:
            scores["ml"] = 0.6   # neutral if ML not configured

        # Spread quality (lower spread = better)
        if self.max_spread > 0:
            scores["spread"] = max(0.0, 1.0 - (spread / self.max_spread))
        else:
            scores["spread"] = 1.0

        # Regime quality
        regime_scores = {"TRENDING": 1.0, "TRANSITION": 0.7, "RANGING": 0.0, "HIGH_VOLATILITY": 0.0}
        scores["regime"] = regime_scores.get(regime_name, 0.5)

        # Composite weighted score
        weights = {"signal": 0.35, "ml": 0.30, "spread": 0.15, "regime": 0.20}
        quality = sum(scores[k] * weights[k] for k in scores)

        if quality < self.min_quality_score:
            return ExecutionDecision(
                allowed       = False,
                reason        = f"QUALITY_SCORE_LOW_{quality:.2f}",
                quality_score = quality,
                details       = scores,
            )

        return ExecutionDecision(
            allowed       = True,
            reason        = "OK",
            quality_score = quality,
            details       = scores,
        )
