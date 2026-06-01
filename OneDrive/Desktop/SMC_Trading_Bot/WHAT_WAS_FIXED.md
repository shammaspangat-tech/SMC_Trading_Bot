# SMC Gold Bot — FINAL v2: All Fixes + Upgrades

## Previous 8 Fixes (all confirmed ✅ in this build)
1. ✅ ta library crash → ADX=0 → ta_replacement.py (pure numpy, no pip)
2. ✅ adx_min restored to 20 — filters choppy markets
3. ✅ RANGING + HIGH_VOLATILITY regimes hard-blocked
4. ✅ Consecutive loss circuit breaker (stop after 4 losses in a row)
5. ✅ London session only (NY removed — 14% WR)
6. ✅ Monthly 6% drawdown circuit breaker
7. ✅ Partial close at 1R, breakeven at 0.8R
8. ✅ Risk raised to 0.5% per trade

---

## New Fixes in This Build

### FIX 9 — ATR Volatility Regime Filter in Strategy (strategy.py)
**Problem:** EMA-ADX fired in flat, low-volatility sessions where ATR was below its
recent average. These are the sessions causing the most losses.
**Fix:** Inside find_trade_signal_ema_adx(), added check:
  - Compute 50-bar ATR median
  - If current ATR < median × 0.9 → return WAIT "LOW_VOLATILITY_REGIME"
**Expected impact:** Reduces trade count by ~15-20%, removes the lowest-quality signals.

### FIX 10 — Ensemble ML Filter (ml_ensemble_filter.py — NEW FILE)
**Problem:** Single XGBoost model inconsistent across walk-forward folds (fold 1: 50% WR,
folds 2-5: 28-36% WR, fold 5: zero trades). Trained on 35% base WR signals.
**Fix:** EnsembleFilter class using XGBoost + LightGBM + GradientBoosting:
  - XGB (threshold 0.65) AND LGB (threshold 0.60) both must approve → TRADE
  - Only one approves → GradientBoosting (0.55) tiebreaker
  - Both reject → SKIP
  - Falls back to single XGB if LGB model not trained yet
**main.py updated** to use EnsembleFilter automatically (zero config change needed).

### FIX 11 — ML Retrain Script (ml_retrain.py — NEW FILE)
**Problem:** ML model trained once on stale data. Gold market regime shifts every 3-4 months.
**Fix:** ml_retrain.py trains all 3 models with 18 features (was 14) including:
  - minute, session_london, session_ny (time-of-day context)
  - atr_percentile_20d (volatility regime signal)
  - ATR regime filter applied during trade generation
**Run monthly:** python ml_retrain.py --file data/xauusd_2004_2024_5m.csv --folds 8

---

## Files Changed
| File | Change |
|------|--------|
| strategy.py | ATR regime filter added to find_trade_signal_ema_adx |
| core/main.py | Ensemble filter wired in (auto-detects if LGB model exists) |
| ml_ensemble_filter.py | NEW — XGBoost + LightGBM + GB tiebreaker ensemble |
| ml_retrain.py | NEW — Full retrain pipeline with 18 features, 8-fold WF |
| requirements.txt | Added lightgbm, optuna, vectorbt, shap |

---

## How to Deploy

### Step 1 — Install dependencies
```bash
pip install xgboost lightgbm scikit-learn joblib optuna pandas numpy
```

### Step 2 — Retrain ML models (do this first)
```bash
python ml_retrain.py --file data/xauusd_2004_2024_5m.csv --folds 8
```
Target output: Ensemble WR ≥ 48% across folds before proceeding.

### Step 3 — Test dry-run
```bash
python core/main.py --dry-run --strategy ema_adx
```
Confirm in output:
- "ADX" is non-zero in debug
- Regime shows TRENDING or TRANSITION (not always RANGING)
- ML shows "XGB=x.xxx LGB=x.xxx" (ensemble active)

### Step 4 — Demo trade (2 months minimum)
Run on a demo MT5 account. Each week verify:
- WR ≥ 45% over past 20 trades
- No week with > 4 consecutive losses
- Monthly DD < 3% (half the 6% limit = safe buffer)

### Step 5 — Funded account (only after Step 4 passes)
```bash
python core/main.py --strategy ema_adx
```
Config already set for Atlas $50K rules. Do not change risk_percent above 0.005.

---

## Realistic Monthly Return Projection

| Win Rate | Monthly Return ($50K, 0.5% risk, 40 trades) | Funded Account Safe? |
|----------|----------------------------------------------|----------------------|
| 35% (current) | +$500 (+1%) | ⚠️ Barely breaks even |
| 42% (post-ensemble estimate) | +$2,200 (+4.4%) | ✅ Yes |
| 45% (target) | +$3,500 (+7%) | ✅ Yes |
| 50% (Jun'25 level) | +$5,000 (+10%) | ✅ Yes |

**The ensemble filter + ATR regime filter together are expected to lift WR from 35% → 42-48%.**
This needs to be confirmed by running ml_retrain.py and checking the walk-forward output.
