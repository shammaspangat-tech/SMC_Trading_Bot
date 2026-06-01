from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

import market_regime_hmm as hmm


def _market(rows: int = 600) -> pd.DataFrame:
    rng = np.random.default_rng(42)
    time = pd.date_range("2022-01-01", periods=rows, freq="5min")
    returns = np.r_[rng.normal(0.0001, 0.001, rows // 2), rng.normal(-0.0001, 0.003, rows - rows // 2)]
    close = 1800 * np.exp(np.cumsum(returns))
    spread = np.maximum(close * 0.0003, 0.05)
    return pd.DataFrame(
        {
            "time": time,
            "open": np.r_[close[0], close[:-1]],
            "high": close + spread,
            "low": close - spread,
            "close": close,
            "volume": rng.integers(100, 1000, rows),
        }
    )


def test_hmm_feature_pipeline_has_required_columns() -> None:
    detector = hmm.HMMMarketRegimeDetector(
        hmm.HMMRegimeConfig(min_train_bars=100, min_test_bars=50, warmup_bars=100)
    )
    features = detector.build_features(_market())

    assert not features.empty
    assert set(hmm.FEATURE_COLUMNS).issubset(features.columns)
    assert np.isfinite(features[hmm.FEATURE_COLUMNS].to_numpy()).all()


def test_walk_forward_fold_plan_uses_expanding_training_windows() -> None:
    validator = hmm.HMMRegimeWalkForwardValidator(
        hmm.HMMRegimeConfig(min_train_bars=200, min_test_bars=100, warmup_bars=50, trend_window=50)
    )
    folds = validator._build_expanding_folds(total_rows=700, folds=3)

    assert len(folds) >= 2
    assert folds[0][0] == 0
    assert folds[1][1] > folds[0][1]
    assert all(test_end > test_start for _, _, test_start, test_end in folds)


def test_fit_fails_closed_without_hmmlearn(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(hmm, "GaussianHMM", None)
    detector = hmm.HMMMarketRegimeDetector(hmm.HMMRegimeConfig(min_train_bars=100))

    with pytest.raises(hmm.HMMDependencyError):
        detector.fit(_market())
