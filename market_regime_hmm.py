from __future__ import annotations

import argparse
import json
import logging
import math
import os
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Iterable

import joblib
import numpy as np
import pandas as pd
from sklearn.preprocessing import RobustScaler

from backtest import load_csv
from config_loader import load_config

try:
    from hmmlearn.hmm import GaussianHMM
except ImportError:  # pragma: no cover - exercised in environments without hmmlearn.
    GaussianHMM = None


LOGGER = logging.getLogger("smc_bot.regime_hmm")


FEATURE_COLUMNS = [
    "log_return",
    "abs_return",
    "realized_volatility",
    "volatility_cluster_ratio",
    "atr_ratio",
    "range_ratio",
    "trend_slope",
    "trend_strength",
    "volume_zscore",
    "session_sin",
    "session_cos",
]


@dataclass(frozen=True)
class HMMRegimeConfig:
    n_states: int = 4
    covariance_type: str = "full"
    n_iter: int = 500
    random_state: int = 42
    min_covar: float = 1e-5
    warmup_bars: int = 240
    volatility_window: int = 48
    trend_window: int = 96
    atr_window: int = 14
    threshold_quantiles: tuple[float, float] = (0.30, 0.70)
    min_train_bars: int = 2_000
    min_test_bars: int = 500
    confidence_floor: float = 0.55


@dataclass(frozen=True)
class RegimeStateProfile:
    state: int
    name: str
    mean_return: float
    realized_volatility: float
    trend_strength: float
    atr_ratio: float
    risk_multiplier: float
    allow_trading: bool


@dataclass(frozen=True)
class WalkForwardFoldResult:
    fold: int
    train_start: str
    train_end: str
    test_start: str
    test_end: str
    train_rows: int
    test_rows: int
    train_log_likelihood: float
    test_log_likelihood: float
    avg_confidence: float
    low_confidence_rate: float
    transition_stability: float
    realized_volatility_spread: float


@dataclass
class RegimeValidationReport:
    folds: list[WalkForwardFoldResult] = field(default_factory=list)
    state_profiles: list[RegimeStateProfile] = field(default_factory=list)

    def to_frame(self) -> pd.DataFrame:
        return pd.DataFrame([asdict(fold) for fold in self.folds])

    def profiles_frame(self) -> pd.DataFrame:
        return pd.DataFrame([asdict(profile) for profile in self.state_profiles])


class HMMDependencyError(RuntimeError):
    pass


class HMMMarketRegimeDetector:
    """
    Gaussian Hidden Markov Model regime detector with leakage-safe feature
    scaling, train-only adaptive thresholds, posterior confidence scoring, and
    walk-forward validation hooks.
    """

    def __init__(self, config: HMMRegimeConfig | None = None, logger: logging.Logger | None = None) -> None:
        self.config = config or HMMRegimeConfig()
        self.logger = logger or LOGGER
        self.scaler = RobustScaler()
        self.model: Any | None = None
        self.state_profiles: dict[int, RegimeStateProfile] = {}
        self.thresholds: dict[str, float] = {}
        self.feature_columns = FEATURE_COLUMNS.copy()

    def _require_hmmlearn(self) -> None:
        if GaussianHMM is None:
            raise HMMDependencyError(
                "hmmlearn is required for institutional HMM regime detection. "
                "Install requirements_advanced_ml.txt before training."
            )

    def build_features(self, market: pd.DataFrame) -> pd.DataFrame:
        df = market.copy()
        required = {"open", "high", "low", "close"}
        missing = sorted(required.difference(df.columns))
        if missing:
            raise ValueError(f"Market data missing required columns: {missing}")

        if "time" in df.columns:
            df["time"] = pd.to_datetime(df["time"], errors="coerce")
        close = df["close"].astype(float)
        high = df["high"].astype(float)
        low = df["low"].astype(float)
        open_ = df["open"].astype(float)
        volume = df["volume"].astype(float) if "volume" in df.columns else pd.Series(0.0, index=df.index)

        log_return = np.log(close / close.shift(1))
        true_range = pd.concat(
            [
                high - low,
                (high - close.shift(1)).abs(),
                (low - close.shift(1)).abs(),
            ],
            axis=1,
        ).max(axis=1)
        atr = true_range.rolling(self.config.atr_window, min_periods=self.config.atr_window).mean()
        realized_vol = log_return.rolling(
            self.config.volatility_window,
            min_periods=self.config.volatility_window,
        ).std()
        ewma_vol = log_return.ewm(span=self.config.volatility_window, adjust=False).std()
        trend = close.pct_change(self.config.trend_window)
        trend_strength = trend.abs() / realized_vol.replace(0, np.nan)
        range_ratio = (high - low) / close.replace(0, np.nan)
        atr_ratio = atr / close.replace(0, np.nan)
        volume_mean = volume.rolling(self.config.volatility_window, min_periods=self.config.volatility_window).mean()
        volume_std = volume.rolling(self.config.volatility_window, min_periods=self.config.volatility_window).std()

        if "time" in df.columns:
            hour = df["time"].dt.hour.fillna(0) + df["time"].dt.minute.fillna(0) / 60.0
        else:
            hour = pd.Series(np.arange(len(df)) % 24, index=df.index, dtype=float)

        features = pd.DataFrame(
            {
                "time": df["time"] if "time" in df.columns else pd.NaT,
                "close": close,
                "log_return": log_return,
                "abs_return": log_return.abs(),
                "realized_volatility": realized_vol,
                "volatility_cluster_ratio": ewma_vol / realized_vol.replace(0, np.nan),
                "atr_ratio": atr_ratio,
                "range_ratio": range_ratio,
                "trend_slope": trend,
                "trend_strength": trend_strength,
                "volume_zscore": (volume - volume_mean) / volume_std.replace(0, np.nan),
                "session_sin": np.sin(2 * np.pi * hour / 24.0),
                "session_cos": np.cos(2 * np.pi * hour / 24.0),
            }
        )
        features = features.replace([np.inf, -np.inf], np.nan).dropna(subset=self.feature_columns)
        return features.reset_index(drop=True)

    def fit(self, market: pd.DataFrame) -> "HMMMarketRegimeDetector":
        self._require_hmmlearn()
        features = self.build_features(market)
        if len(features) < self.config.min_train_bars:
            raise ValueError(
                f"Need at least {self.config.min_train_bars} feature rows for HMM training; got {len(features)}"
            )

        x_train = self.scaler.fit_transform(features[self.feature_columns])
        model = GaussianHMM(
            n_components=self.config.n_states,
            covariance_type=self.config.covariance_type,
            n_iter=self.config.n_iter,
            random_state=self.config.random_state,
            min_covar=self.config.min_covar,
            verbose=False,
        )
        model.fit(x_train)
        states = model.predict(x_train)
        posterior = model.predict_proba(x_train)
        self.model = model
        self.thresholds = self._fit_adaptive_thresholds(features)
        self.state_profiles = self._profile_states(features, states)

        self.logger.info(
            "hmm_regime_fit_complete",
            extra={
                "rows": len(features),
                "n_states": self.config.n_states,
                "avg_confidence": float(np.max(posterior, axis=1).mean()),
                "log_likelihood": float(model.score(x_train)),
            },
        )
        return self

    def predict(self, market: pd.DataFrame) -> pd.DataFrame:
        if self.model is None:
            raise RuntimeError("HMM regime detector is not fitted.")
        features = self.build_features(market)
        if features.empty:
            return pd.DataFrame()

        x = self.scaler.transform(features[self.feature_columns])
        states = self.model.predict(x)
        posterior = self.model.predict_proba(x)
        confidence = posterior.max(axis=1)

        out = features[["time", "close"] + self.feature_columns].copy()
        out["state"] = states
        out["confidence"] = confidence
        out["low_confidence"] = out["confidence"] < self.config.confidence_floor
        out["regime"] = [self.state_profiles.get(int(s), self._fallback_profile(int(s))).name for s in states]
        out["risk_multiplier"] = [
            self.state_profiles.get(int(s), self._fallback_profile(int(s))).risk_multiplier for s in states
        ]
        out["allow_trading"] = [
            self.state_profiles.get(int(s), self._fallback_profile(int(s))).allow_trading for s in states
        ]
        for state_idx in range(self.config.n_states):
            out[f"state_{state_idx}_prob"] = posterior[:, state_idx]
        return out

    def score(self, market: pd.DataFrame) -> float:
        if self.model is None:
            raise RuntimeError("HMM regime detector is not fitted.")
        features = self.build_features(market)
        x = self.scaler.transform(features[self.feature_columns])
        return float(self.model.score(x))

    def save(self, path: str | os.PathLike[str]) -> None:
        payload = {
            "config": asdict(self.config),
            "scaler": self.scaler,
            "model": self.model,
            "state_profiles": self.state_profiles,
            "thresholds": self.thresholds,
            "feature_columns": self.feature_columns,
        }
        joblib.dump(payload, path)

    @classmethod
    def load(cls, path: str | os.PathLike[str]) -> "HMMMarketRegimeDetector":
        payload = joblib.load(path)
        detector = cls(HMMRegimeConfig(**payload["config"]))
        detector.scaler = payload["scaler"]
        detector.model = payload["model"]
        detector.state_profiles = payload["state_profiles"]
        detector.thresholds = payload["thresholds"]
        detector.feature_columns = payload["feature_columns"]
        return detector

    def _fit_adaptive_thresholds(self, features: pd.DataFrame) -> dict[str, float]:
        low_q, high_q = self.config.threshold_quantiles
        return {
            "vol_low": float(features["realized_volatility"].quantile(low_q)),
            "vol_high": float(features["realized_volatility"].quantile(high_q)),
            "trend_high": float(features["trend_strength"].quantile(high_q)),
            "atr_high": float(features["atr_ratio"].quantile(high_q)),
        }

    def _profile_states(self, features: pd.DataFrame, states: np.ndarray) -> dict[int, RegimeStateProfile]:
        profiles: dict[int, RegimeStateProfile] = {}
        thresholds = self.thresholds or self._fit_adaptive_thresholds(features)
        state_frame = features.copy()
        state_frame["state"] = states

        for state, group in state_frame.groupby("state"):
            mean_return = float(group["log_return"].mean())
            realized_volatility = float(group["realized_volatility"].median())
            trend_strength = float(group["trend_strength"].median())
            atr_ratio = float(group["atr_ratio"].median())
            name = self._name_state(mean_return, realized_volatility, trend_strength, atr_ratio, thresholds)
            risk_multiplier = self._risk_multiplier(name, realized_volatility, thresholds)
            profiles[int(state)] = RegimeStateProfile(
                state=int(state),
                name=name,
                mean_return=mean_return,
                realized_volatility=realized_volatility,
                trend_strength=trend_strength,
                atr_ratio=atr_ratio,
                risk_multiplier=risk_multiplier,
                allow_trading=name not in {"HIGH_VOLATILITY", "CHAOTIC"},
            )
        return profiles

    @staticmethod
    def _name_state(
        mean_return: float,
        realized_volatility: float,
        trend_strength: float,
        atr_ratio: float,
        thresholds: dict[str, float],
    ) -> str:
        if realized_volatility >= thresholds["vol_high"] and atr_ratio >= thresholds["atr_high"]:
            return "CHAOTIC"
        if realized_volatility >= thresholds["vol_high"]:
            return "HIGH_VOLATILITY"
        if trend_strength >= thresholds["trend_high"] and mean_return > 0:
            return "BULL_TREND"
        if trend_strength >= thresholds["trend_high"] and mean_return < 0:
            return "BEAR_TREND"
        if realized_volatility <= thresholds["vol_low"]:
            return "LOW_VOL_RANGE"
        return "TRANSITION"

    @staticmethod
    def _risk_multiplier(name: str, realized_volatility: float, thresholds: dict[str, float]) -> float:
        base = {
            "BULL_TREND": 1.0,
            "BEAR_TREND": 1.0,
            "TRANSITION": 0.65,
            "LOW_VOL_RANGE": 0.35,
            "HIGH_VOLATILITY": 0.20,
            "CHAOTIC": 0.0,
        }.get(name, 0.25)
        if realized_volatility > thresholds["vol_high"]:
            base *= 0.75
        return float(max(0.0, min(1.0, base)))

    @staticmethod
    def _fallback_profile(state: int) -> RegimeStateProfile:
        return RegimeStateProfile(
            state=state,
            name="UNKNOWN",
            mean_return=0.0,
            realized_volatility=0.0,
            trend_strength=0.0,
            atr_ratio=0.0,
            risk_multiplier=0.0,
            allow_trading=False,
        )


class HMMRegimeWalkForwardValidator:
    def __init__(self, config: HMMRegimeConfig | None = None, logger: logging.Logger | None = None) -> None:
        self.config = config or HMMRegimeConfig()
        self.logger = logger or LOGGER

    def run(self, market: pd.DataFrame, folds: int = 5) -> tuple[RegimeValidationReport, pd.DataFrame]:
        if folds < 1:
            raise ValueError("folds must be >= 1")
        if len(market) < self.config.min_train_bars + self.config.min_test_bars:
            raise ValueError("Not enough historical data for walk-forward HMM validation.")

        fold_plan = self._build_expanding_folds(len(market), folds)
        report = RegimeValidationReport()
        predictions: list[pd.DataFrame] = []

        for fold_idx, (train_start, train_end, test_start, test_end) in enumerate(fold_plan, start=1):
            train = market.iloc[train_start:train_end].reset_index(drop=True)
            test = market.iloc[test_start:test_end].reset_index(drop=True)
            detector = HMMMarketRegimeDetector(self.config, logger=self.logger).fit(train)
            fold_pred = detector.predict(test)
            fold_pred["fold"] = fold_idx
            predictions.append(fold_pred)

            train_score = detector.score(train)
            test_score = detector.score(test)
            transition_stability = self._transition_stability(fold_pred["state"].to_numpy())
            vol_spread = self._regime_volatility_spread(fold_pred)
            report.folds.append(
                WalkForwardFoldResult(
                    fold=fold_idx,
                    train_start=self._time_value(train, 0),
                    train_end=self._time_value(train, len(train) - 1),
                    test_start=self._time_value(test, 0),
                    test_end=self._time_value(test, len(test) - 1),
                    train_rows=len(train),
                    test_rows=len(test),
                    train_log_likelihood=train_score,
                    test_log_likelihood=test_score,
                    avg_confidence=float(fold_pred["confidence"].mean()) if not fold_pred.empty else 0.0,
                    low_confidence_rate=float(fold_pred["low_confidence"].mean()) if not fold_pred.empty else 1.0,
                    transition_stability=transition_stability,
                    realized_volatility_spread=vol_spread,
                )
            )
            report.state_profiles.extend(detector.state_profiles.values())
            self.logger.info(
                "hmm_walk_forward_fold_complete",
                extra={
                    "fold": fold_idx,
                    "train_rows": len(train),
                    "test_rows": len(test),
                    "test_log_likelihood": test_score,
                },
            )

        all_predictions = pd.concat(predictions, ignore_index=True) if predictions else pd.DataFrame()
        return report, all_predictions

    def _build_expanding_folds(self, total_rows: int, folds: int) -> list[tuple[int, int, int, int]]:
        feature_padding = max(
            self.config.warmup_bars,
            self.config.trend_window,
            self.config.volatility_window,
            self.config.atr_window,
        )
        min_train_raw = self.config.min_train_bars + feature_padding
        min_test_raw = self.config.min_test_bars + feature_padding
        usable = total_rows - min_train_raw
        test_size = max(min_test_raw, usable // folds)
        fold_plan = []
        for fold in range(folds):
            train_start = 0
            train_end = min_train_raw + fold * test_size
            test_start = train_end
            test_end = min(test_start + test_size, total_rows)
            if test_end - test_start >= min_test_raw:
                fold_plan.append((train_start, train_end, test_start, test_end))
        if not fold_plan:
            raise ValueError("Fold plan is empty; increase data length or reduce min_train/min_test bars.")
        return fold_plan

    @staticmethod
    def _time_value(df: pd.DataFrame, idx: int) -> str:
        if "time" not in df.columns or df.empty:
            return str(idx)
        return str(pd.to_datetime(df["time"].iloc[idx]))

    @staticmethod
    def _transition_stability(states: np.ndarray) -> float:
        if len(states) < 2:
            return 0.0
        return float(np.mean(states[1:] == states[:-1]))

    @staticmethod
    def _regime_volatility_spread(predictions: pd.DataFrame) -> float:
        if predictions.empty or predictions["state"].nunique() < 2:
            return 0.0
        grouped = predictions.groupby("state")["realized_volatility"].median()
        return float(grouped.max() - grouped.min())


def write_dashboard(predictions: pd.DataFrame, report: RegimeValidationReport, out_path: str | os.PathLike[str]) -> None:
    if predictions.empty:
        raise ValueError("Cannot write dashboard without predictions.")
    try:
        import plotly.graph_objects as go
        from plotly.subplots import make_subplots
    except ImportError as exc:
        raise RuntimeError("plotly is required for the HMM dashboard. Install requirements_advanced_ml.txt.") from exc

    fig = make_subplots(
        rows=3,
        cols=1,
        shared_xaxes=True,
        vertical_spacing=0.05,
        subplot_titles=("Price by HMM Regime", "Posterior Confidence", "Realized Volatility"),
    )
    for regime, group in predictions.groupby("regime"):
        fig.add_trace(
            go.Scatter(
                x=group["time"],
                y=group["close"],
                mode="markers",
                name=f"price:{regime}",
                marker={"size": 4},
            ),
            row=1,
            col=1,
        )
    fig.add_trace(
        go.Scatter(x=predictions["time"], y=predictions["confidence"], mode="lines", name="confidence"),
        row=2,
        col=1,
    )
    fig.add_trace(
        go.Scatter(
            x=predictions["time"],
            y=predictions["realized_volatility"],
            mode="lines",
            name="realized_volatility",
        ),
        row=3,
        col=1,
    )
    fig.update_layout(
        title="HMM Market Regime Validation Dashboard",
        template="plotly_white",
        height=900,
        legend_orientation="h",
    )
    metrics_json = report.to_frame().to_json(orient="records")
    html = fig.to_html(include_plotlyjs="cdn", full_html=True)
    html = html.replace(
        "</body>",
        f"<script type=\"application/json\" id=\"walk-forward-report\">{metrics_json}</script></body>",
    )
    Path(out_path).write_text(html, encoding="utf-8")


def configure_logging(level: str = "INFO") -> None:
    logging.basicConfig(
        level=getattr(logging, level.upper(), logging.INFO),
        format="%(asctime)s %(levelname)s %(name)s %(message)s",
    )


def _parse_config(path: str | None) -> HMMRegimeConfig:
    if not path:
        project_config = load_config().get("regime_hmm", {})
        if "threshold_quantiles" in project_config:
            project_config["threshold_quantiles"] = tuple(project_config["threshold_quantiles"])
        return HMMRegimeConfig(**project_config)
    payload = json.loads(Path(path).read_text(encoding="utf-8"))
    return HMMRegimeConfig(**payload)


def main(argv: Iterable[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Train and validate an HMM market regime detector.")
    parser.add_argument("--file", default="data/xauusd_10y_5m.csv", help="Real historical OHLCV CSV.")
    parser.add_argument("--out-dir", default="regime_hmm_results")
    parser.add_argument("--folds", type=int, default=5)
    parser.add_argument("--config-json", default=None, help="Optional JSON file matching HMMRegimeConfig fields.")
    parser.add_argument("--log-level", default="INFO")
    args = parser.parse_args(list(argv) if argv is not None else None)

    configure_logging(args.log_level)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    config = _parse_config(args.config_json)
    market = load_csv(args.file)
    validator = HMMRegimeWalkForwardValidator(config)
    report, predictions = validator.run(market, folds=args.folds)
    report.to_frame().to_csv(out_dir / "walk_forward_regime_report.csv", index=False)
    report.profiles_frame().to_csv(out_dir / "state_profiles.csv", index=False)
    predictions.to_csv(out_dir / "regime_predictions.csv", index=False)
    write_dashboard(predictions, report, out_dir / "regime_dashboard.html")

    detector = HMMMarketRegimeDetector(config).fit(market)
    detector.save(out_dir / "hmm_regime_detector.joblib")
    print("HMM regime validation complete")
    print(report.to_frame().to_string(index=False))
    print(f"\nFiles saved in: {out_dir}")


if __name__ == "__main__":
    main()
