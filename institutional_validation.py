from __future__ import annotations

import argparse
import json
import logging
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

import strategy
from backtest import calculate_performance_metrics, load_csv, run_backtest
from config_loader import load_config
from regime_detector import detect_market_regime
from validate_simple_strategy import DEFAULT_PARAMS, simulate_simple


LOGGER = logging.getLogger("smc_bot.institutional_validation")


@dataclass(frozen=True)
class CostModel:
    spread: float = 0.30
    slippage: float = 0.05
    commission: float = 0.0
    latency_bars: int = 1
    spread_volatility_multiplier: float = 1.5


@dataclass(frozen=True)
class PeriodSpec:
    name: str
    start: str
    end: str
    source_file: str


def configure_logging() -> None:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s %(message)s",
    )


def slice_period(df: pd.DataFrame, start: str, end: str) -> pd.DataFrame:
    if "time" not in df.columns:
        raise ValueError("Historical validation requires a time column.")
    time = pd.to_datetime(df["time"], utc=True, errors="coerce")
    start_ts = pd.Timestamp(start, tz="UTC")
    end_ts = pd.Timestamp(end, tz="UTC")
    mask = (time >= start_ts) & (time <= end_ts)
    return df.loc[mask].reset_index(drop=True)


def latest_periods() -> list[PeriodSpec]:
    return [
        PeriodSpec(
            name="last_month_available_2026",
            start="2026-04-28",
            end="2026-05-28",
            source_file="xauusd_60d_5m.csv",
        ),
        PeriodSpec(
            name="last_full_year_available_local",
            start="2024-09-30",
            end="2025-09-30",
            source_file="data/xauusd_2004_2024_5m.csv",
        ),
    ]


def select_periods(names: set[str] | None = None) -> list[PeriodSpec]:
    periods = latest_periods()
    if not names:
        return periods
    return [period for period in periods if period.name in names]


def apply_latency_proxy(df: pd.DataFrame, latency_bars: int) -> pd.DataFrame:
    if latency_bars <= 0:
        return df
    out = df.copy()
    for col in ("open", "high", "low", "close"):
        out[col] = out[col].shift(-latency_bars)
    return out.dropna(subset=["open", "high", "low", "close"]).reset_index(drop=True)


def volatility_adjusted_spread(df: pd.DataFrame, base_spread: float, multiplier: float) -> float:
    close = df["close"].astype(float)
    realized = close.pct_change().rolling(48, min_periods=12).std()
    current = float(realized.median()) if not realized.dropna().empty else 0.0
    high = float(realized.quantile(0.80)) if not realized.dropna().empty else current
    if current <= 0:
        return base_spread
    return float(base_spread * max(1.0, min(multiplier, high / current)))


def monte_carlo_stress(trades: list[dict[str, Any]], iterations: int = 2_000, seed: int = 42) -> dict[str, float]:
    pnl = np.array([float(t["pnl"]) for t in trades], dtype=float)
    if pnl.size == 0:
        return {
            "mc_iterations": iterations,
            "mc_p05_equity": 0.0,
            "mc_p50_equity": 0.0,
            "mc_p95_drawdown": 0.0,
            "mc_risk_of_ruin_equity_lt_0": 0.0,
        }
    rng = np.random.default_rng(seed)
    terminal = np.empty(iterations)
    max_dd = np.empty(iterations)
    for idx in range(iterations):
        sample = rng.choice(pnl, size=pnl.size, replace=True)
        curve = sample.cumsum()
        peak = np.maximum.accumulate(np.insert(curve, 0, 0.0))[1:]
        terminal[idx] = curve[-1]
        max_dd[idx] = float((peak - curve).max()) if len(curve) else 0.0
    return {
        "mc_iterations": float(iterations),
        "mc_p05_equity": float(np.quantile(terminal, 0.05)),
        "mc_p50_equity": float(np.quantile(terminal, 0.50)),
        "mc_p95_drawdown": float(np.quantile(max_dd, 0.95)),
        "mc_risk_of_ruin_equity_lt_0": float(np.mean(terminal < 0.0)),
    }


def regime_segmented_analytics(df: pd.DataFrame, trades: list[dict[str, Any]]) -> pd.DataFrame:
    if not trades:
        return pd.DataFrame()
    config = load_config()
    rows = []
    for trade in trades:
        idx = int(trade["i"])
        sub = df.iloc[: idx + 1].reset_index(drop=True)
        regime = detect_market_regime(sub, config.get("regime_detection", {}))
        rows.append({**trade, "regime": regime["name"], "regime_risk_multiplier": regime["risk_multiplier"]})
    trade_df = pd.DataFrame(rows)
    grouped = []
    for regime_name, group in trade_df.groupby("regime"):
        metrics = calculate_performance_metrics(group.to_dict("records"))
        grouped.append({
            "regime": regime_name,
            "trades": len(group),
            "equity": float(group["pnl"].sum()),
            "winrate": float((group["result"] == "WIN").mean() * 100),
            "expectancy": metrics["expectancy"],
            "profit_factor": metrics["profit_factor"],
            "max_drawdown": metrics["max_drawdown"],
        })
    return pd.DataFrame(grouped)


def validate_period(period: PeriodSpec, strategy_name: str, cost: CostModel, out_dir: Path) -> dict[str, Any]:
    raw = load_csv(period.source_file)
    df = slice_period(raw, period.start, period.end)
    if len(df) < 300:
        raise ValueError(f"{period.name} has too few bars after slicing: {len(df)}")

    adjusted_spread = volatility_adjusted_spread(df, cost.spread, cost.spread_volatility_multiplier)
    latency_df = apply_latency_proxy(df, cost.latency_bars)
    if strategy_name == "ema_adx":
        params = {**DEFAULT_PARAMS, **load_config().get("strategies", {}).get("ema_adx", {})}
        report = simulate_simple(
            latency_df,
            params=params,
            lookahead=50,
            warmup=260,
            spread=adjusted_spread,
            commission=cost.commission,
            slippage=cost.slippage,
            max_trades_per_day=2,
        )
    else:
        strategy.current_strategy = strategy_name
        report = run_backtest(
            latency_df,
            lookahead=50,
            warmup=260,
            spread=adjusted_spread,
            commission=cost.commission,
            slippage=cost.slippage,
            max_trades_per_day=2,
            signal_window=600,
        )
    trades = report["trades"]
    trade_df = pd.DataFrame(trades)
    if not trade_df.empty:
        trade_df["equity_curve"] = trade_df["pnl"].cumsum()
        trade_df.to_csv(out_dir / f"{period.name}_{strategy_name}_trades.csv", index=False)

    regime_report = regime_segmented_analytics(latency_df, trades)
    if not regime_report.empty:
        regime_report.to_csv(out_dir / f"{period.name}_{strategy_name}_regime_segments.csv", index=False)

    metrics = report["metrics"]
    summary = {
        "period": period.name,
        "source_file": period.source_file,
        "start": period.start,
        "end": period.end,
        "bars": len(df),
        "strategy": strategy_name,
        "data_type": "OHLCV_5M_NOT_TICK_BID_ASK",
        "spread": adjusted_spread,
        "slippage": cost.slippage,
        "commission": cost.commission,
        "latency_bars": cost.latency_bars,
        "trades": report["total"],
        "wins": report["wins"],
        "losses": report["losses"],
        "unresolved": report["unresolved"],
        "winrate": report["winrate"],
        "equity": report["equity"],
        "avg_pnl": report["avg_pnl"],
        **metrics,
        **monte_carlo_stress(trades),
    }
    LOGGER.info("validation_period_complete", extra=summary)
    return summary


def write_dashboard(summary: pd.DataFrame, out_path: Path) -> None:
    try:
        import plotly.express as px
    except ImportError:
        return
    fig = px.bar(
        summary,
        x="period",
        y="equity",
        color="strategy",
        hover_data=["trades", "winrate", "profit_factor", "max_drawdown", "mc_p05_equity"],
        title="Institutional Validation Summary",
    )
    fig.write_html(out_path)


def main() -> None:
    parser = argparse.ArgumentParser(description="Run institutional validation on available real historical data.")
    parser.add_argument("--out-dir", default="institutional_validation_results")
    parser.add_argument("--strategies", default="ema_adx,adaptive_smc")
    parser.add_argument("--periods", default="", help="Comma-separated period names; empty runs all configured periods.")
    parser.add_argument("--spread", type=float, default=0.30)
    parser.add_argument("--slippage", type=float, default=0.05)
    parser.add_argument("--commission", type=float, default=0.0)
    parser.add_argument("--latency-bars", type=int, default=1)
    args = parser.parse_args()

    configure_logging()
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    cost = CostModel(
        spread=args.spread,
        slippage=args.slippage,
        commission=args.commission,
        latency_bars=args.latency_bars,
    )
    summaries = []
    period_names = {p.strip() for p in args.periods.split(",") if p.strip()} or None
    for strategy_name in [s.strip() for s in args.strategies.split(",") if s.strip()]:
        for period in select_periods(period_names):
            summaries.append(validate_period(period, strategy_name, cost, out_dir))
    summary_df = pd.DataFrame(summaries)
    summary_df.to_csv(out_dir / "validation_summary.csv", index=False)
    (out_dir / "validation_metadata.json").write_text(
        json.dumps(
            {
                "standards": "real historical OHLCV validation with spread, slippage, latency proxy, MC stress, regime segmentation",
                "limitation": "local repository does not contain true tick-level bid/ask data for 2025-05-28 to 2026-05-28",
                "cost_model": asdict(cost),
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    write_dashboard(summary_df, out_dir / "validation_dashboard.html")
    print("Institutional validation complete")
    print(summary_df.to_string(index=False))
    print(f"\nFiles saved in: {out_dir}")


if __name__ == "__main__":
    main()
