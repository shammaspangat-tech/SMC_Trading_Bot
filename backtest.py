import argparse
import json
import os

import numpy as np
import pandas as pd

import strategy
from config_loader import load_config
from regime_detector import detect_market_regime
from strategy_engine import StrategyEngine


def load_csv(path):
    df = pd.read_csv(path)
    df.columns = [c.strip() if isinstance(c, str) else c for c in df.columns]

    df = df.rename(columns={
        'Time': 'time', 'TIME': 'time',
        'Datetime': 'time', 'DATE': 'time', 'Date': 'time',
        'Open': 'open', 'OPEN': 'open',
        'High': 'high', 'HIGH': 'high',
        'Low': 'low', 'LOW': 'low',
        'Close': 'close', 'CLOSE': 'close',
        'Volume': 'volume', 'VOLUME': 'volume',
    })

    if 'time' in df.columns:
        df['time'] = pd.to_datetime(df['time'], errors='coerce')

    for col in ['open', 'high', 'low', 'close', 'volume']:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors='coerce')

    must_have = ['open', 'high', 'low', 'close']
    missing = [col for col in must_have if col not in df.columns]
    if missing:
        raise ValueError(f"CSV missing required columns: {', '.join(missing)}")

    df = df.dropna(subset=must_have)
    if 'time' in df.columns:
        df = df.sort_values('time')

    return df.reset_index(drop=True)


def calculate_performance_metrics(trades):
    pnl = np.array([t['pnl'] for t in trades], dtype=float)
    if len(pnl) == 0:
        return {
            'gross_profit': 0.0,
            'gross_loss': 0.0,
            'profit_factor': 0.0,
            'expectancy': 0.0,
            'max_drawdown': 0.0,
            'recovery_factor': 0.0,
            'sharpe': 0.0,
        }

    gross_profit = pnl[pnl > 0].sum()
    gross_loss = abs(pnl[pnl < 0].sum())
    equity_curve = pnl.cumsum()
    running_peak = np.maximum.accumulate(np.insert(equity_curve, 0, 0.0))[1:]
    max_drawdown = (running_peak - equity_curve).max()
    profit_factor = gross_profit / gross_loss if gross_loss > 0 else float('inf') if gross_profit > 0 else 0.0
    recovery_factor = equity_curve[-1] / max_drawdown if max_drawdown > 0 else 0.0
    sharpe = (pnl.mean() / pnl.std(ddof=1)) * np.sqrt(len(pnl)) if len(pnl) > 1 and pnl.std(ddof=1) > 0 else 0.0

    return {
        'gross_profit': float(gross_profit),
        'gross_loss': float(gross_loss),
        'profit_factor': float(profit_factor),
        'expectancy': float(pnl.mean()),
        'max_drawdown': float(max_drawdown),
        'recovery_factor': float(recovery_factor),
        'sharpe': float(sharpe),
    }


def _get_signal(df):
    sname = getattr(strategy, 'current_strategy', 'smc')
    strategy_config = getattr(strategy, 'current_strategy_config', {})
    if sname in ('adaptive_smc', 'institutional_smc'):
        config = load_config()
        regime = detect_market_regime(df, config.get('regime_detection', {}))
        return StrategyEngine(config).generate_signal(sname, df, regime=regime)
    if sname == 'ema_adx':
        return strategy.find_trade_signal_ema_adx(df, **strategy_config)
    if sname == 'simple':
        return strategy.find_trade_signal_simple(df)
    if sname == 'rsi':
        return strategy.find_trade_signal_rsi(df)
    if sname == 'donchian':
        return strategy.find_trade_signal_donchian(df)
    return strategy.find_trade_signal(df)


def _entry_price(mid_price, direction, spread, slippage):
    if direction == 'BUY':
        return mid_price + spread / 2 + slippage
    return mid_price - spread / 2 - slippage


def _mark_to_market_exit(mid_price, direction, spread, slippage):
    if direction == 'BUY':
        return mid_price - spread / 2 - slippage
    return mid_price + spread / 2 + slippage


def run_backtest(df, lookahead=50, warmup=210, debug_signals=False, signals_out=None,
                 spread=0.0, commission=0.0, slippage=0.0, max_trades_per_day=2,
                 signal_window=600):
    trades = []
    signals = []
    trades_per_day = {}

    for i in range(warmup, len(df) - 1):
        start_idx = max(0, i + 1 - signal_window) if signal_window else 0
        sub = df.iloc[start_idx: i + 1].reset_index(drop=True)
        signal, direction, top, bot, sl, tp, reason, debug = _get_signal(sub)

        if debug_signals:
            signals.append({
                'i': i,
                'time': df['time'].iloc[i] if 'time' in df.columns else None,
                'signal': signal,
                'direction': direction,
                'reason': reason,
                'debug': debug,
            })

        if signal != 'BULLSEYE':
            continue

        trade_time = pd.to_datetime(df['time'].iloc[i]) if 'time' in df.columns else None
        trade_day = trade_time.date() if trade_time is not None and not pd.isna(trade_time) else None
        if trade_day is not None:
            trades_today = trades_per_day.get(trade_day, 0)
            if trades_today >= max_trades_per_day:
                continue
            trades_per_day[trade_day] = trades_today + 1

        entry = _entry_price(sub['close'].iloc[-1], direction, spread, slippage)
        outcome = None

        for j in range(i + 1, min(i + 1 + lookahead, len(df))):
            high = df['high'].iloc[j]
            low = df['low'].iloc[j]
            if direction == 'BUY':
                if low <= sl:
                    outcome = ('LOSS', sl - entry - commission)
                    break
                if high >= tp:
                    outcome = ('WIN', tp - entry - commission)
                    break
            else:
                if high >= sl:
                    outcome = ('LOSS', entry - sl - commission)
                    break
                if low <= tp:
                    outcome = ('WIN', entry - tp - commission)
                    break

        if outcome is None:
            last_close = df['close'].iloc[min(i + lookahead, len(df) - 1)]
            exit_price = _mark_to_market_exit(last_close, direction, spread, slippage)
            pnl = exit_price - entry if direction == 'BUY' else entry - exit_price
            outcome = ('UNRESOLVED', pnl - commission)

        trades.append({
            'i': i,
            'time': df['time'].iloc[i] if 'time' in df.columns else None,
            'direction': direction,
            'entry': entry,
            'sl': sl,
            'tp': tp,
            'result': outcome[0],
            'pnl': outcome[1],
        })

    wins = [t for t in trades if t['result'] == 'WIN']
    losses = [t for t in trades if t['result'] == 'LOSS']
    unresolved = [t for t in trades if t['result'] == 'UNRESOLVED']
    total = len(trades)
    equity = sum(t['pnl'] for t in trades)

    return {
        'trades': trades,
        'total': total,
        'wins': len(wins),
        'losses': len(losses),
        'unresolved': len(unresolved),
        'winrate': len(wins) / total * 100 if total else 0.0,
        'equity': equity,
        'avg_pnl': equity / total if total else 0.0,
        'metrics': calculate_performance_metrics(trades),
        'signals': signals,
    }


def main():
    parser = argparse.ArgumentParser(description='Backtest strategy on real OHLC CSV data')
    parser.add_argument('--file', '-f', required=True, help='CSV file with OHLC data')
    parser.add_argument('--warmup', type=int, default=210, help='Warmup bars before evaluating signals')
    parser.add_argument('--lookahead', type=int, default=50, help='Bars to look ahead for SL/TP')
    parser.add_argument('--spread', type=float, default=0.0, help='Round-trip spread estimate in price units')
    parser.add_argument('--commission', type=float, default=0.0, help='Commission per completed trade in price units')
    parser.add_argument('--slippage', type=float, default=0.0, help='Slippage per entry/exit in price units')
    parser.add_argument('--debug-signals', action='store_true', help='Save signal evaluation log to CSV')
    parser.add_argument('--signals-out', default='signals_log.csv', help='Path to save signal log')
    parser.add_argument('--strategy', choices=['smc', 'simple', 'ema_adx', 'rsi', 'donchian', 'institutional_smc', 'adaptive_smc'], default='ema_adx')
    args = parser.parse_args()

    if not os.path.exists(args.file):
        raise FileNotFoundError(f"CSV not found: {args.file}")

    strategy.current_strategy = args.strategy
    if args.strategy == 'ema_adx':
        strategy.current_strategy_config = load_config().get('strategies', {}).get('ema_adx', {})
    df = load_csv(args.file)
    report = run_backtest(
        df,
        lookahead=args.lookahead,
        warmup=args.warmup,
        debug_signals=args.debug_signals,
        signals_out=args.signals_out,
        spread=args.spread,
        commission=args.commission,
        slippage=args.slippage,
    )

    print('Backtest summary:')
    print(f" Strategy: {args.strategy}")
    print(f" Total trades: {report['total']}")
    print(f" Wins: {report['wins']}  Losses: {report['losses']}  Unresolved: {report['unresolved']}")
    print(f" Winrate: {report['winrate']:.2f}%  Equity: {report['equity']:.2f}  Avg PnL: {report['avg_pnl']:.4f}")

    metrics = report['metrics']
    pf = metrics['profit_factor']
    pf_text = 'inf' if np.isinf(pf) else f"{pf:.2f}"
    print(f" Profit Factor: {pf_text}  Expectancy: {metrics['expectancy']:.4f}  Sharpe: {metrics['sharpe']:.2f}")
    print(f" Max Drawdown: {metrics['max_drawdown']:.2f}  Recovery Factor: {metrics['recovery_factor']:.2f}")

    if args.debug_signals:
        out_rows = []
        for sig in report['signals']:
            out_rows.append({
                'i': sig['i'],
                'time': sig['time'],
                'signal': sig['signal'],
                'direction': sig['direction'],
                'reason': sig['reason'],
                'debug': json.dumps(sig['debug'], default=str),
            })
        pd.DataFrame(out_rows).to_csv(args.signals_out, index=False)
        print(f"Saved {len(out_rows)} signal evaluations to {args.signals_out}")


if __name__ == '__main__':
    main()
