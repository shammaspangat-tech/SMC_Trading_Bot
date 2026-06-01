import strategy
from liquidity_sweep import detect_liquidity_sweep


class StrategyEngine:
    def __init__(self, config):
        self.config = config or {}

    def generate_signal(self, strategy_name, df, regime=None):
        regime = regime or {}
        if strategy_name == "adaptive_smc":
            import logging
            logging.getLogger("smc_bot").warning(
                "adaptive_smc disabled - falling back to ema_adx (poor backtest: WR=25.6%, PF=0.75)"
            )
            strategy_name = "ema_adx"

        if not regime.get("allow_trading", True):
            return "WAIT", "NONE", 0, 0, 0, 0, regime.get("reason", "REGIME_BLOCK"), {"regime": regime}

        if strategy_name == "institutional_smc":
            return strategy.find_trade_signal_institutional_smc(
                df,
                regime=regime,
                **self.config.get("strategies", {}).get("institutional_smc", {}),
            )

        return self._legacy_signal(strategy_name, df)

    def _legacy_signal(self, strategy_name, df):
        if strategy_name == "ema_adx":
            params = self.config.get("strategies", {}).get("ema_adx", {})
            return strategy.find_trade_signal_ema_adx(df, **params)
        if strategy_name == "simple":
            return strategy.find_trade_signal_simple(df)
        if strategy_name == "rsi":
            return strategy.find_trade_signal_rsi(df)
        if strategy_name == "donchian":
            return strategy.find_trade_signal_donchian(df)
        return strategy.find_trade_signal(df)

    def _adaptive_smc(self, df, regime):
        preferred = self.config.get("adaptive_regime", {}).get("strategy_by_regime", {})
        selected = preferred.get(regime.get("name"), "institutional_smc")
        signal = self.generate_signal(selected, df, regime)
        debug = signal[-1] if isinstance(signal[-1], dict) else {}
        debug["adaptive_selected_strategy"] = selected
        return (*signal[:-1], debug)


def apply_liquidity_confirmation(df, direction, debug, config):
    sweep_cfg = config.get("liquidity_sweep", {})
    if not sweep_cfg.get("enabled", True):
        return True, debug
    sweep = detect_liquidity_sweep(
        df,
        direction=direction,
        lookback=int(sweep_cfg.get("lookback", 30)),
        atr_period=int(sweep_cfg.get("atr_period", 14)),
        min_rejection_atr=float(sweep_cfg.get("min_rejection_atr", 0.20)),
        close_back_inside=bool(sweep_cfg.get("close_back_inside", True)),
    )
    debug["liquidity_sweep"] = sweep
    if sweep_cfg.get("require_for_entry", True) and not sweep["detected"]:
        return False, debug
    return True, debug
