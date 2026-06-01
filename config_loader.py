import copy
import os

import yaml


DEFAULT_CONFIG = {
    "bot": {
        "symbol": "XAUUSD",
        "strategy": "ema_adx",
        "candle_count": 260,
        "loop_seconds": 60,
    },
    "risk": {
        "account_size": 50000.0,
        "risk_percent": 0.005,
        "daily_loss_limit_percent": 0.02,
        "max_drawdown_percent": 0.05,
        "daily_profit_target_percent": 0.015,
        "daily_loss_limit": 1000.0,
        "max_drawdown": 2500.0,
        "daily_profit_target": 750.0,
        "max_trades_per_day": 2,
        "max_spread": 0.50,
    },
    "spread_protection": {
        "spike_multiplier": 2.5,
        "lookback": 30,
        "cooldown_bars": 3,
        "min_samples": 10,
    },
    "news_shutdown": {
        "enabled": True,
        "buffer_minutes": 30,
        "fail_closed": True,
    },
    "regime_detection": {
        "min_bars": 220,
        "atr_period": 14,
        "adx_period": 14,
        "ema_fast": 50,
        "ema_slow": 200,
        "trend_adx": 18,
        "trend_ema_distance_atr": 0.25,
        "range_adx": 14,
        "range_ema_distance_atr": 0.18,
        "high_volatility_ratio": 1.8,
        "trade_unknown": False,
    },
    "regime_hmm": {
        "n_states": 4,
        "covariance_type": "full",
        "n_iter": 500,
        "random_state": 42,
        "min_covar": 0.00001,
        "warmup_bars": 240,
        "volatility_window": 48,
        "trend_window": 96,
        "atr_window": 14,
        "threshold_quantiles": [0.30, 0.70],
        "min_train_bars": 2000,
        "min_test_bars": 500,
        "confidence_floor": 0.55,
    },
    "adaptive_regime": {
        "strategy_by_regime": {
            "TRENDING": "institutional_smc",
            "TRANSITION": "ema_adx",
            "RANGING": "rsi",
            "HIGH_VOLATILITY": "donchian",
        },
    },
    "liquidity_sweep": {
        "enabled": True,
        "require_for_entry": True,
        "lookback": 30,
        "atr_period": 14,
        "min_rejection_atr": 0.20,
        "close_back_inside": True,
    },
    "dynamic_risk": {
        "min_risk_percent": 0.001,
        "max_risk_percent": 0.005,
        "defensive_drawdown_percent": 0.03,
        "defensive_drawdown_multiplier": 0.5,
        "daily_profit_lock_percent": 0.01,
        "profit_lock_multiplier": 0.5,
        "use_ml_confidence": True,
        "ml_floor_probability": 0.50,
        "ml_full_probability": 0.80,
    },
    "sessions": {
        "timezone": "UTC",
        "allowed": [
            {"name": "London", "start_hour": 7, "end_hour": 12},
        ],
    },
    "strategies": {
        "ema_adx": {
            "short_ema": 50,
            "long_ema": 200,
            "atr_period": 14,
            "adx_period": 14,
            "adx_min": 0,
            "sl_atr_mult": 1.5,
            "tp_mult": 2.0,
            "atr_min": 0.5,
            "min_ema_separation_atr": 0,
            "min_slope_atr": 0,
        },
        "institutional_smc": {
            "atr_period": 14,
            "fvg_lookback": 40,
            "min_gap_atr": 0.04,
            "displacement_atr": 0.45,
            "ob_displacement_atr": 0.75,
            "swing_proximity_atr": 0.65,
            "min_confluence": 3,
            "require_liquidity_sweep": True,
            "sweep_lookback": 30,
            "sl_buffer_atr": 0.25,
            "tp_mult": 3.0,
        },
    },
    "ml_filter": {
        "enabled": False,
        "model_path": "models/xgboost_trade_filter.joblib",
        "threshold": 0.70,
        "min_probability_log": True,
    },
}


def deep_merge(base, override):
    merged = copy.deepcopy(base)
    for key, value in (override or {}).items():
        if isinstance(value, dict) and isinstance(merged.get(key), dict):
            merged[key] = deep_merge(merged[key], value)
        else:
            merged[key] = value
    return merged


def load_config(path="config.yaml"):
    if not os.path.exists(path):
        return copy.deepcopy(DEFAULT_CONFIG)
    with open(path, "r", encoding="utf-8") as handle:
        loaded = yaml.safe_load(handle) or {}
    return deep_merge(DEFAULT_CONFIG, loaded)
