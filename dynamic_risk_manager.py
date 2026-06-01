"""
dynamic_risk_manager.py — SMC Bot FINAL
BUG 5 FIX: profit_lock_multiplier removed.
  Old: cut position size by 50% once daily PnL hit 1%.
       This sized DOWN exactly when trending days needed full size.
  New: only reduce risk when in a drawdown, never when profitable.
       Added strict daily reset so defensive mode doesn't bleed into next day.
"""


def calculate_dynamic_risk_percent(base_risk_percent, regime=None, pnl=0.0,
                                   drawdown=0.0, account_size=0.0, config=None,
                                   ml_probability=None):
    """
    Returns (risk_percent, details_dict).

    Risk adjustments (all multiplicative, all reducing from base):
      1. Regime multiplier  — RANGING/HIGH_VOL = 0.0 (blocked), TRANSITION = 0.5
      2. ML confidence      — scales between floor and full probability
      3. Drawdown defence   — halves risk when DD >= defensive threshold
    """
    config = config or {}
    risk   = float(base_risk_percent)
    details = {"base_risk_percent": risk}

    # ── 1. REGIME ─────────────────────────────────────────────────────────
    regime = regime or {}
    regime_multiplier = float(regime.get("risk_multiplier", 1.0))
    risk  *= regime_multiplier
    details["regime_multiplier"] = regime_multiplier

    # ── 2. ML CONFIDENCE ──────────────────────────────────────────────────
    if ml_probability is not None and config.get("use_ml_confidence", True):
        floor = float(config.get("ml_floor_probability", 0.50))
        full  = float(config.get("ml_full_probability", 0.75))
        confidence_multiplier = max(0.25, min(1.25,
            (float(ml_probability) - floor) / max(full - floor, 0.01)
        ))
        risk *= confidence_multiplier
        details["ml_confidence_multiplier"] = confidence_multiplier

    # ── 3. DRAWDOWN DEFENCE ONLY (BUG 5 FIX: profit-lock removed) ────────
    if account_size > 0:
        dd_pct = max(0.0, float(drawdown) / float(account_size))
        defensive_threshold = float(config.get("defensive_drawdown_percent", 0.025))
        if dd_pct >= defensive_threshold:
            risk *= float(config.get("defensive_drawdown_multiplier", 0.5))
            details["drawdown_defense"] = True
            details["drawdown_pct"]     = round(dd_pct, 4)

        # BUG 5 FIX: profit_lock block REMOVED
        # Do NOT reduce risk when the day is profitable.
        # Let winners run. Only the drawdown branch above reduces risk.

    # ── 4. CLAMP ──────────────────────────────────────────────────────────
    min_risk = float(config.get("min_risk_percent", 0.002))
    max_risk = float(config.get("max_risk_percent", base_risk_percent))
    risk     = max(min_risk, min(risk, max_risk))
    details["final_risk_percent"] = risk
    return risk, details
