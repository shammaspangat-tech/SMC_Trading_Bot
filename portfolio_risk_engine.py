"""
portfolio_risk_engine.py — SMC Bot FINAL
VAR, Expected Shortfall, Monte Carlo, heat limits.

Bug 8 fix: Monte Carlo fixed seed=42 removed.
  Old: rng = np.random.default_rng(42)  — deterministic, not stochastic
  New: rng = np.random.default_rng()    — random seed per call
       Pass seed explicitly only for reproducible test runs.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from typing import Optional
from dataclasses import dataclass


@dataclass
class RiskAssessment:
    allowed:          bool
    reason:           str
    var_95:           float = 0.0
    var_99:           float = 0.0
    expected_shortfall: float = 0.0
    current_heat:     float = 0.0
    max_heat:         float = 0.0
    monte_carlo_p10:  float = 0.0


class PortfolioRiskEngine:
    """
    Checks portfolio-level risk before allowing a new trade.
    Uses historical VaR, Expected Shortfall, and Monte Carlo.
    """

    def __init__(self,
                 account_size:       float = 50_000.0,
                 max_heat_pct:       float = 0.03,    # max 3% of account at risk at once
                 var_95_limit_pct:   float = 0.02,    # reject if 95% VaR > 2%
                 mc_iterations:      int   = 1_000,
                 ewma_lambda:        float = 0.94):   # EWMA decay for covariance
        self.account_size      = account_size
        self.max_heat          = max_heat_pct * account_size
        self.var_95_limit      = var_95_limit_pct * account_size
        self.mc_iterations     = mc_iterations
        self.ewma_lambda       = ewma_lambda

    def check(self,
              trades:       pd.DataFrame,
              new_sl_risk:  float,
              seed:         Optional[int] = None) -> RiskAssessment:
        """
        Args:
            trades:      historical trade DataFrame with 'pnl' column
            new_sl_risk: dollar risk on the proposed new trade (entry - SL * lots)
            seed:        for reproducible tests only; leave None for live trading

        Returns:
            RiskAssessment with allowed=True/False
        """
        if trades is None or len(trades) < 10:
            return RiskAssessment(allowed=True, reason="INSUFFICIENT_HISTORY")

        pnl_series = trades["pnl"].astype(float).values

        # ── HEAT CHECK ───────────────────────────────────────────────────
        # Current open risk estimate = drawdown from recent peak
        equity_curve = np.cumsum(pnl_series)
        current_heat = float(equity_curve.max() - equity_curve[-1])
        current_heat = max(0.0, current_heat) + new_sl_risk

        if current_heat > self.max_heat:
            return RiskAssessment(
                allowed=False, reason="HEAT_LIMIT",
                current_heat=current_heat, max_heat=self.max_heat,
            )

        # ── HISTORICAL VAR ───────────────────────────────────────────────
        var_95 = float(np.percentile(pnl_series, 5))   # negative = loss
        var_99 = float(np.percentile(pnl_series, 1))
        es_mask = pnl_series <= var_95
        es      = float(pnl_series[es_mask].mean()) if es_mask.any() else var_95

        if abs(var_95) > self.var_95_limit:
            return RiskAssessment(
                allowed=False, reason="VAR_LIMIT",
                var_95=var_95, var_99=var_99, expected_shortfall=es,
            )

        # ── MONTE CARLO ──────────────────────────────────────────────────
        # Bug 8 fix: no fixed seed in live mode
        rng      = np.random.default_rng(seed)   # seed=None → random
        mean_pnl = float(np.mean(pnl_series))
        std_pnl  = float(np.std(pnl_series)) or 1.0
        sim      = rng.normal(mean_pnl, std_pnl, self.mc_iterations)
        mc_p10   = float(np.percentile(sim, 10))

        return RiskAssessment(
            allowed=True, reason="OK",
            var_95=var_95, var_99=var_99,
            expected_shortfall=es,
            current_heat=current_heat, max_heat=self.max_heat,
            monte_carlo_p10=mc_p10,
        )

    def ewma_covariance(self, returns: np.ndarray) -> float:
        """
        EWMA variance estimate (single-asset).
        More responsive to recent volatility than rolling std.
        lambda=0.94 is RiskMetrics standard.
        """
        n = len(returns)
        if n < 2:
            return float(np.var(returns)) if n else 0.0
        var = float(np.var(returns[:10])) if n >= 10 else float(np.var(returns))
        lam = self.ewma_lambda
        for r in returns[10:]:
            var = lam * var + (1 - lam) * r ** 2
        return var

    def monte_carlo_stress(self,
                           trades:      pd.DataFrame,
                           iterations:  int = 2_000,
                           seed:        Optional[int] = None) -> dict:
        """
        Full Monte Carlo stress test.
        Bug 8 fix: seed=None by default (was fixed at 42).
        Pass seed=42 only for reproducible test/research runs.
        """
        if trades is None or trades.empty:
            return {"max_drawdown_p95": 0, "max_drawdown_p99": 0, "ruin_probability": 0}

        pnl = trades["pnl"].astype(float).values
        rng = np.random.default_rng(seed)   # Bug 8 fix: random by default

        max_dds = []
        ruins   = 0
        ruin_threshold = -0.10 * self.account_size

        for _ in range(iterations):
            sampled = rng.choice(pnl, size=len(pnl), replace=True)
            equity  = np.cumsum(sampled)
            peak    = np.maximum.accumulate(equity)
            dd      = float((equity - peak).min())
            max_dds.append(dd)
            if equity.min() < ruin_threshold:
                ruins += 1

        max_dds = np.array(max_dds)
        return {
            "max_drawdown_p50":  float(np.percentile(max_dds, 50)),
            "max_drawdown_p95":  float(np.percentile(max_dds, 5)),
            "max_drawdown_p99":  float(np.percentile(max_dds, 1)),
            "ruin_probability":  ruins / iterations,
            "iterations":        iterations,
        }
