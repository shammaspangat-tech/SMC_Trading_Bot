"""Parameter sweep for EMA+ATR strategy to find best configuration."""

import pandas as pd
import strategy
import itertools

def sweep_params(csv_file, param_ranges, warmup=50):
    """
    Sweep parameter combinations and return results sorted by equity and winrate.
    
    param_ranges: dict with param names as keys and lists of values as values.
    e.g., {'short_ema': [20, 30, 50], 'long_ema': [100, 150, 200], ...}
    """
    df = pd.read_csv(csv_file)
    df.columns = [c.strip() if isinstance(c, str) else c for c in df.columns]
    df = df.rename(columns={
        'Time': 'time', 'TIME': 'time', 'time': 'time', 'Datetime': 'time', 'Date': 'time'
    })
    if 'time' in df.columns:
        df['time'] = pd.to_datetime(df['time'], errors='coerce')
    for c in ['open','high','low','close','volume']:
        if c in df.columns:
            df[c] = pd.to_numeric(df[c], errors='coerce')
    df = df.dropna(subset=[c for c in ['open','high','low','close'] if c in df.columns])
    df = df.reset_index(drop=True)

    results = []
    param_keys = list(param_ranges.keys())
    param_values = list(param_ranges.values())
    
    combos = list(itertools.product(*param_values))
    print(f"Testing {len(combos)} parameter combinations...")
    
    for idx, combo in enumerate(combos):
        kwargs = dict(zip(param_keys, combo))
        
        # Run backtest for this combo
        trades = []
        equity = 0.0
        for i in range(warmup, len(df) - 1):
            sub = df.iloc[: i + 1].reset_index(drop=True)
            signal, direction, top, bot, sl, tp, reason, debug = strategy.find_trade_signal_simple(sub, **kwargs)
            
            if signal == 'BULLSEYE':
                entry = sub['close'].iloc[-1]
                outcome = None
                for j in range(i + 1, min(i + 51, len(df))):
                    high = df['high'].iloc[j]
                    low = df['low'].iloc[j]
                    if direction == 'BUY':
                        if low <= sl:
                            outcome = ('LOSS', sl - entry)
                            break
                        if high >= tp:
                            outcome = ('WIN', tp - entry)
                            break
                    else:
                        if high >= sl:
                            outcome = ('LOSS', entry - sl)
                            break
                        if low <= tp:
                            outcome = ('WIN', entry - tp)
                            break
                if outcome is None:
                    last_close = df['close'].iloc[min(i + 50, len(df) - 1)]
                    pnl = (last_close - entry) if direction == 'BUY' else (entry - last_close)
                    outcome = ('UNRESOLVED', pnl)
                
                trades.append({'result': outcome[0], 'pnl': outcome[1]})
                equity += outcome[1]
        
        if len(trades) > 0:
            wins = len([t for t in trades if t['result'] == 'WIN'])
            winrate = wins / len(trades) * 100
        else:
            wins = 0
            winrate = 0.0
        
        results.append({
            'short_ema': kwargs.get('short_ema'),
            'long_ema': kwargs.get('long_ema'),
            'atr_period': kwargs.get('atr_period'),
            'sl_atr_mult': kwargs.get('sl_atr_mult'),
            'tp_mult': kwargs.get('tp_mult'),
            'atr_min': kwargs.get('atr_min'),
            'total_trades': len(trades),
            'wins': wins,
            'winrate': winrate,
            'equity': equity,
            'avg_pnl': equity / len(trades) if len(trades) > 0 else 0.0,
        })
        
        if (idx + 1) % max(1, len(combos) // 10) == 0:
            print(f"  {idx + 1} / {len(combos)} done")
    
    # Sort by winrate (descending), then equity (descending)
    results_df = pd.DataFrame(results)
    results_df = results_df.sort_values(['winrate', 'equity'], ascending=[False, False])
    
    return results_df

if __name__ == '__main__':
    # Define parameter ranges to sweep
    param_ranges = {
        'short_ema': [30, 50, 70],
        'long_ema': [150, 200, 250],
        'atr_period': [10, 14, 20],
        'sl_atr_mult': [1.0, 1.5, 2.0],
        'tp_mult': [1.5, 2.0, 2.5],
        'atr_min': [0.3, 0.5, 0.8],
    }
    
    results = sweep_params('xauusd_60d_5m.csv', param_ranges, warmup=50)
    
    print("\n" + "=" * 100)
    print("TOP 10 CONFIGURATIONS (sorted by winrate, then equity):")
    print("=" * 100)
    print(results.head(10).to_string(index=False))
    
    # Save full results
    results.to_csv('param_sweep_results.csv', index=False)
    print("\nFull results saved to param_sweep_results.csv")
    
    # Highlight configs with >= 33.3% winrate
    good = results[results['winrate'] >= 33.3]
    print("\n" + "=" * 100)
    print(f"CONFIGS WITH >= 33.3% WINRATE: {len(good)} out of {len(results)}")
    print("=" * 100)
    if len(good) > 0:
        print(good.head(5).to_string(index=False))
    else:
        print("No configurations achieved 33.3% winrate. Check other parameters.")
