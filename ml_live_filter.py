import os

import joblib
import numpy as np
import pandas as pd

from ml_trade_filter import FEATURE_COLUMNS, prepare_market
from validate_simple_strategy import DEFAULT_PARAMS


_MODEL_CACHE = {}


def load_model(model_path):
    if model_path not in _MODEL_CACHE:
        if not os.path.exists(model_path):
            raise FileNotFoundError(f"ML model not found: {model_path}")
        _MODEL_CACHE[model_path] = joblib.load(model_path)
    return _MODEL_CACHE[model_path]


def latest_trade_features(df, direction, params=None):
    params = {**DEFAULT_PARAMS, **(params or {})}
    market = prepare_market(df, params)
    row = market.iloc[-1].copy()
    row["direction_num"] = 1 if direction == "BUY" else -1
    features = {}
    for col in FEATURE_COLUMNS:
        value = row[col]
        if pd.isna(value) or np.isinf(value):
            return None
        features[col] = float(value)
    return pd.DataFrame([features], columns=FEATURE_COLUMNS)


def approve_trade(df, direction, model_path, threshold, params=None):
    features = latest_trade_features(df, direction, params=params)
    if features is None:
        return False, 0.0
    model = load_model(model_path)
    probability = float(model.predict_proba(features)[0, 1])
    return probability >= threshold, probability
