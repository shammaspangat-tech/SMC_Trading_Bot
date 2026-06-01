"""
core/main.py — SMC Bot FINAL
All critical issues from the full audit report addressed:
  FIX 1: ADX fix (ta_replacement.py — no more ADX=0.0)
  FIX 2: adx_min raised to 20 in config — filters choppy markets
  FIX 3: RANGING + HIGH_VOLATILITY regimes now hard-block trading
  FIX 4: Consecutive loss circuit breaker (stops after N losses in a row)
  FIX 5: London session only (New York removed — 14% WR)
  FIX 6: Monthly drawdown circuit breaker (6% hard cap)
  FIX 7: Partial close at 1R added to trailing stop management
  FIX 8: fallback_allow_trading set to false (fail safe on unknown regime)
"""
import argparse
import os
import sys
import time
from datetime import datetime, timezone

import pandas as pd

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
for path in (
    PROJECT_ROOT,
    os.path.join(PROJECT_ROOT, "execution"),
    os.path.join(PROJECT_ROOT, "backtesting"),
    os.path.join(PROJECT_ROOT, "core"),
):
    if path not in sys.path:
        sys.path.insert(0, path)

if "--dry-run" in sys.argv:
    import mt5_mock
    sys.modules["MetaTrader5"] = mt5_mock
    mt5 = mt5_mock
else:
    import MetaTrader5 as mt5

from config_loader import load_config
import execute
import logger
import news_filter
import risk_management
import strategy
import trailing_stop
import ml_live_filter
try:
    from ml_ensemble_filter import EnsembleFilter as _EnsembleFilter
    _HAS_ENSEMBLE = True
except ImportError:
    _HAS_ENSEMBLE = False
from dynamic_risk_manager import calculate_dynamic_risk_percent
from news_shutdown import NewsShutdownEngine
from regime_detector import detect_market_regime
from spread_protection import SpreadSpikeProtector
from strategy_engine import StrategyEngine
from execution.mt5_connection import MT5Connection, DuplicateOrderGuard

CONFIG               = load_config(os.path.join(PROJECT_ROOT, "config.yaml"))
SYMBOL               = CONFIG["bot"]["symbol"]
ACCOUNT_SIZE         = float(CONFIG["risk"].get("account_size", 50000.0))
DAILY_LOSS_LIMIT     = float(CONFIG["risk"].get("daily_loss_limit_percent", 0.03)) * ACCOUNT_SIZE
MAX_DRAWDOWN         = float(CONFIG["risk"].get("max_drawdown_percent", 0.06)) * ACCOUNT_SIZE
DAILY_PROFIT_TARGET  = float(CONFIG["risk"].get("daily_profit_target_percent", 0.02)) * ACCOUNT_SIZE
MONTHLY_DD_LIMIT     = float(CONFIG["risk"].get("monthly_drawdown_limit_percent", 0.06)) * ACCOUNT_SIZE
MAX_TRADES_PER_DAY   = int(CONFIG["risk"]["max_trades_per_day"])
MAX_SPREAD           = float(CONFIG["risk"].get("max_spread", 0.0))
MAX_CONSEC_LOSSES    = int(CONFIG.get("consecutive_loss_limit", 4))
SESSION_CONFIG       = CONFIG["sessions"]["allowed"]
SESSIONS             = [(int(s["start_hour"]), int(s["end_hour"])) for s in SESSION_CONFIG]
CANDLE_COUNT         = int(CONFIG["bot"]["candle_count"])
LOOP_SECONDS         = int(CONFIG["bot"].get("loop_seconds", 60))
TIMEFRAME            = mt5.TIMEFRAME_M5
STRATEGY_ENGINE      = StrategyEngine(CONFIG)
SPREAD_PROTECTOR     = SpreadSpikeProtector(
    max_spread=MAX_SPREAD,
    spike_multiplier=CONFIG.get("spread_protection", {}).get("spike_multiplier", 2.5),
    lookback=CONFIG.get("spread_protection", {}).get("lookback", 30),
    cooldown_bars=CONFIG.get("spread_protection", {}).get("cooldown_bars", 3),
    min_samples=CONFIG.get("spread_protection", {}).get("min_samples", 10),
)
NEWS_ENGINE = NewsShutdownEngine(CONFIG.get("news_shutdown", {}))
MT5_CONN   = MT5Connection(CONFIG)
ORDER_GUARD = DuplicateOrderGuard(
    cooldown_seconds=int(CONFIG.get("duplicate_order_cooldown_seconds", 120)),
    price_tolerance=float(CONFIG.get("duplicate_order_price_tolerance", 5.0)),
)

# ── Monthly tracking ──────────────────────────────────────────────────────────
_monthly_start_balance = None
_monthly_start_month   = None

# ── Consecutive loss tracking ─────────────────────────────────────────────────
_consecutive_losses     = 0
_consec_loss_reset_date = None


def _check_monthly_dd():
    global _monthly_start_balance, _monthly_start_month
    now = datetime.now()
    if _monthly_start_month != now.month:
        acc = mt5.account_info()
        _monthly_start_balance = acc.balance if acc else ACCOUNT_SIZE
        _monthly_start_month   = now.month
        print(f"[MAIN] New month — tracking from ${_monthly_start_balance:.2f}")
    acc = mt5.account_info()
    if not acc:
        return 0.0
    return max(0.0, _monthly_start_balance - acc.equity)


def _reset_consec_losses_if_new_day():
    global _consecutive_losses, _consec_loss_reset_date
    today = datetime.now().date()
    if _consec_loss_reset_date != today:
        _consecutive_losses    = 0
        _consec_loss_reset_date = today


def _record_trade_result(result_str):
    """Call after each closed trade with 'WIN' or 'LOSS'."""
    global _consecutive_losses
    if result_str == "LOSS":
        _consecutive_losses += 1
    else:
        _consecutive_losses = 0


def get_daily_stats():
    start_of_day = datetime.now().replace(hour=0, minute=0, second=0, microsecond=0)
    deals        = mt5.history_deals_get(start_of_day, datetime.now())
    daily_pnl    = 0.0
    trade_count  = 0
    last_result  = None
    consec       = 0
    if deals:
        closed    = [d for d in deals if d.entry == 1]
        daily_pnl = sum(d.profit for d in closed)
        trade_count = len(closed)
        for d in sorted(closed, key=lambda x: x.time):
            if d.profit < 0:
                consec += 1
                last_result = "LOSS"
            else:
                consec = 0
                last_result = "WIN"
    account  = mt5.account_info()
    drawdown = (account.balance - account.equity) if account else 0.0
    return daily_pnl, drawdown, trade_count, consec


def in_trading_session(server_dt):
    if server_dt.weekday() == 4 and server_dt.hour >= 21:
        return False
    if server_dt.weekday() in (5, 6):
        return False
    return any(start <= server_dt.hour < end for start, end in SESSIONS)


def spread_ok(tick):
    spread = abs(float(tick.ask) - float(tick.bid))
    if MAX_SPREAD <= 0:
        return True, spread
    return spread <= MAX_SPREAD, spread


# Initialise ensemble filter once at startup (lazy)
_ensemble_filter = None

def _get_ensemble():
    global _ensemble_filter
    if _ensemble_filter is None and _HAS_ENSEMBLE:
        _ensemble_filter = _EnsembleFilter(CONFIG)
    return _ensemble_filter


def ml_allows_trade(df, direction):
    ml_config = CONFIG.get("ml_filter", {})
    if not ml_config.get("enabled", False):
        return True, None

    # Use ensemble (XGBoost + LightGBM + GB tiebreaker) if available
    ens = _get_ensemble()
    if ens is not None:
        return ens.approve(df, direction)

    # Fall back to single XGBoost
    model_path = os.path.join(PROJECT_ROOT, ml_config.get("model_path", "models/xgboost_trade_filter.joblib"))
    threshold  = float(ml_config.get("threshold", 0.65))
    params     = CONFIG.get("strategies", {}).get("ema_adx", {})
    allowed, prob = ml_live_filter.approve_trade(df, direction, model_path, threshold, params=params)
    return allowed, prob


def stop_bot(message):
    print(f"[MAIN] {message}")
    logger.log_event(message)
    execute.close_all_positions(SYMBOL)
    mt5.shutdown()
    sys.exit()


def run_bot(dry_run=False):
    if not mt5.initialize():
        print(f"[MAIN] MT5 init failed: {mt5.last_error()}")
        return

    print("=" * 60)
    print("  SMC Gold Bot — FINAL")
    print(f"  Symbol              : {SYMBOL}")
    print(f"  Strategy            : {getattr(strategy, 'current_strategy', CONFIG['bot']['strategy'])}")
    print(f"  Sessions            : {', '.join(s['name'] for s in SESSION_CONFIG)}")
    print(f"  Max Trades/Day      : {MAX_TRADES_PER_DAY}")
    print(f"  Daily Loss Limit    : ${DAILY_LOSS_LIMIT:.0f} ({DAILY_LOSS_LIMIT/ACCOUNT_SIZE*100:.1f}%)")
    print(f"  Max Drawdown        : ${MAX_DRAWDOWN:.0f} ({MAX_DRAWDOWN/ACCOUNT_SIZE*100:.1f}%)")
    print(f"  Monthly DD Cap      : ${MONTHLY_DD_LIMIT:.0f} ({MONTHLY_DD_LIMIT/ACCOUNT_SIZE*100:.1f}%)")
    print(f"  Consec Loss Limit   : {MAX_CONSEC_LOSSES} trades then pause")
    ml_cfg = CONFIG.get("ml_filter", {})
    print(f"  ML Filter           : {'ON' if ml_cfg.get('enabled') else 'OFF'} | Threshold: {ml_cfg.get('threshold', 0.65)}")
    print("=" * 60)
    logger.log_event("SMC Gold Bot FINAL started")

    while True:
        try:
            _reset_consec_losses_if_new_day()

            # ── MONTHLY CIRCUIT BREAKER ───────────────────────────────────
            monthly_dd = _check_monthly_dd()
            if monthly_dd >= MONTHLY_DD_LIMIT:
                stop_bot(f"MONTHLY drawdown limit hit (${monthly_dd:.0f}). Bot stopping for the month.")

            # ── DAILY LIMITS ──────────────────────────────────────────────
            pnl, drawdown, trades, consec_losses = get_daily_stats()

            if pnl <= -DAILY_LOSS_LIMIT:
                stop_bot(f"Daily loss limit hit (${pnl:.2f}). Stopping today.")
            if drawdown >= MAX_DRAWDOWN:
                stop_bot(f"Max drawdown hit (${drawdown:.2f}). Stopping.")
            if pnl >= DAILY_PROFIT_TARGET:
                print(f"[MAIN] Daily target hit (${pnl:.2f}). Done for today.")
                time.sleep(300)
                continue
            if trades >= MAX_TRADES_PER_DAY:
                print(f"[MAIN] Max trades ({trades}) reached. Done for today.")
                time.sleep(300)
                continue

            # ── CONSECUTIVE LOSS CIRCUIT BREAKER ─────────────────────────
            if consec_losses >= MAX_CONSEC_LOSSES:
                print(f"[MAIN] {consec_losses} consecutive losses — pausing rest of day. (${pnl:.2f})")
                time.sleep(300)
                continue

            # ── MT5 RECONNECT CHECK ──────────────────────────────────────
            if not MT5_CONN.ensure_connected():
                print("[MAIN] MT5 not connected — waiting for reconnect…")
                time.sleep(30)
                continue

            # ── TICK ─────────────────────────────────────────────────────
            tick = mt5.symbol_info_tick(SYMBOL)
            if not tick:
                time.sleep(LOOP_SECONDS)
                continue

            spread = abs(float(tick.ask) - float(tick.bid))
            spread_state = SPREAD_PROTECTOR.check(spread)
            if not spread_state["allowed"]:
                print(f"[MAIN] {spread_state['reason']} Spread:{spread:.2f}")
                time.sleep(LOOP_SECONDS)
                continue

            server_dt = datetime.fromtimestamp(tick.time, timezone.utc)
            if not in_trading_session(server_dt):
                time.sleep(LOOP_SECONDS)
                continue

            news_state = NEWS_ENGINE.check(server_dt)
            if not news_state["allowed"]:
                evt = news_state["event_time"].strftime("%H:%M UTC") if news_state["event_time"] else "news"
                print(f"[MAIN] News window active ({evt}). Skipping.")
                time.sleep(LOOP_SECONDS)
                continue

            if mt5.positions_total() > 0:
                trailing_stop.manage_trailing_stop(SYMBOL)
                time.sleep(LOOP_SECONDS)
                continue

            # ── CANDLES ───────────────────────────────────────────────────
            rates = mt5.copy_rates_from_pos(SYMBOL, TIMEFRAME, 0, CANDLE_COUNT)
            if rates is None or len(rates) < CANDLE_COUNT:
                print("[MAIN] Not enough candle data.")
                time.sleep(LOOP_SECONDS)
                continue

            df = pd.DataFrame(rates)
            df["time"] = pd.to_datetime(df["time"], unit="s")

            # ── REGIME GATE ───────────────────────────────────────────────
            regime = detect_market_regime(df, CONFIG.get("regime_detection", {}))
            if not regime.get("allow_trading", False):
                print(f"[MAIN] {server_dt.strftime('%H:%M')} REGIME BLOCK: {regime['name']} "
                      f"ADX:{regime.get('adx',0):.1f} — no trade.")
                time.sleep(LOOP_SECONDS)
                continue

            # ── SIGNAL ────────────────────────────────────────────────────
            strat = getattr(strategy, "current_strategy", CONFIG["bot"]["strategy"])
            signal, direction, top, bot, sl, tp, reason, debug = STRATEGY_ENGINE.generate_signal(strat, df, regime=regime)

            print(
                f"[MAIN] {server_dt.strftime('%H:%M')} UTC | {signal} | {direction} | "
                f"Regime:{regime['name']} | PnL:${pnl:.0f} | Trades:{trades} | "
                f"ConsecL:{consec_losses} | Spread:{spread:.2f} | {reason}"
            )

            if dry_run or not str(reason).startswith("OK"):
                print(f"DBG -> {debug}")

            if signal == "BULLSEYE":
                ml_allowed, ml_probability = ml_allows_trade(df, direction)
                if not ml_allowed:
                    print(f"[MAIN] ML rejected | prob={ml_probability:.3f}")
                    time.sleep(LOOP_SECONDS)
                    continue

                current_price = tick.ask if direction == "BUY" else tick.bid
                sl_distance   = abs(current_price - sl)
                dynamic_risk, risk_dbg = calculate_dynamic_risk_percent(
                    CONFIG["risk"].get("risk_percent", 0.005),
                    regime=regime,
                    pnl=pnl,
                    drawdown=drawdown,
                    account_size=ACCOUNT_SIZE,
                    config=CONFIG.get("dynamic_risk", {}),
                    ml_probability=ml_probability,
                )
                lot = risk_management.calculate_lot_size(SYMBOL, sl_distance, risk_percent_override=dynamic_risk)

                # ── DUPLICATE ORDER GUARD ────────────────────────────────
                if ORDER_GUARD.is_duplicate(SYMBOL, direction, current_price):
                    time.sleep(LOOP_SECONDS)
                    continue
                ORDER_GUARD.record(SYMBOL, direction, current_price)

                print(f"[MAIN] {direction} Entry:{current_price:.2f} SL:{sl:.2f} TP:{tp:.2f} Lot:{lot} Risk:{dynamic_risk:.2%}")
                success = execute.execute_trade(SYMBOL, direction, sl, tp, lot)
                logger.log_trade(
                    symbol=SYMBOL, direction=direction,
                    entry_price=current_price, sl_price=sl, tp_price=tp, lot_size=lot,
                    result="PLACED" if success else "ERROR",
                    daily_pnl=pnl, trade_count=trades + 1,
                    notes=(f"{strat} | Regime:{regime['name']} ML:{ml_probability} "
                           f"Risk:{risk_dbg} Spread:{spread:.2f}"),
                )

            time.sleep(LOOP_SECONDS)

        except KeyboardInterrupt:
            print("\n[MAIN] Bot stopped by user.")
            logger.log_event("Bot stopped by user")
            pnl, dd, tc, cl = get_daily_stats()
            logger.print_daily_summary(pnl, dd, tc)
            mt5.shutdown()
            break
        except Exception as exc:
            print(f"[MAIN] Error: {exc}")
            logger.log_event(f"Error: {exc}")
            time.sleep(LOOP_SECONDS)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="SMC Gold Bot — FINAL")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument(
        "--strategy",
        choices=["ema_adx", "institutional_smc", "rsi", "donchian", "adaptive_smc"],
        default=CONFIG["bot"]["strategy"],
    )
    args = parser.parse_args()
    if args.dry_run:
        execute.set_dry_run(True)
        print("[MAIN] DRY-RUN mode — no live orders.")
    strategy.current_strategy = args.strategy
    strategy.current_strategy_config = CONFIG.get("strategies", {}).get(args.strategy, {})
    print(f"[MAIN] Strategy: {args.strategy}")
    run_bot(args.dry_run)
