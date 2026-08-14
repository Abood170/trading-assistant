#!/usr/bin/env python3
"""
End-to-end demo — runs with NO api keys and NO network.

    python run_demo.py

It exercises: provider -> quality gate -> features -> regime -> strategy ->
macro context -> signal -> risk engine -> backtest -> metrics -> walk-forward
-> Monte Carlo -> paper trading.

The data is SYNTHETIC. Any number printed below is a plumbing check, not a
strategy result. Replace SyntheticProvider with a real provider before drawing
a single conclusion about any strategy.
"""
import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "backend"))

from datetime import datetime, timedelta, timezone

import pandas as pd

from app.backtesting.engine import run_backtest
from app.backtesting.metrics import summarize
from app.backtesting.validation import monte_carlo, walk_forward
from app.config.settings import INSTRUMENTS, RiskConfig, StrategyConfig
from app.data.base import resample
from app.data.context import (EconomicEvent, IMPACT_HIGH, StaticCalendarProvider,
                              StaticNewsProvider, NewsItem, build_macro_context)
from app.data.providers import SyntheticProvider
from app.data.quality import validate_ohlcv
from app.features.engine import compute_features
from app.portfolio.paper import PaperBroker
from app.risk.engine import AccountState
from app.signals.generator import generate_signal
from app.strategies.rule_based import Breakout, MeanReversion, TrendFollowing

pd.set_option("display.width", 140)
LINE = "=" * 78


def banner(t):
    print(f"\n{LINE}\n{t}\n{LINE}")


def main():
    spec = INSTRUMENTS["XAU/USD"]
    cfg = StrategyConfig(strategy_id="trend_following", version="1.0.0")
    risk_cfg = RiskConfig(account_equity=10_000, risk_per_trade_pct=1.0)
    tf = "1h"

    # ---------------------------------------------------------------- 1. data
    banner("1. DATA INGESTION + QUALITY GATE")
    provider = SyntheticProvider(seed=11, start_price=2350.0, vol=0.0035, market="gold")
    env = provider.fetch_ohlcv(spec.symbol, tf, limit=6000)
    df = env.frame
    rep = validate_ohlcv(df, spec.symbol, tf, env.source)
    print(f"source={env.source}  rows={len(df)}  period={df.index[0]} -> {df.index[-1]}")
    print(f"quality: {rep.summary()}   ok={rep.ok}   age={rep.age_seconds:.0f}s")

    # ---------------------------------------------------------- 2. features
    banner("2. FEATURES + REGIME (latest bar)")
    feats = compute_features(df, cfg, tf)
    htf = compute_features(resample(df, "4h"), cfg, "4h")
    last = feats.iloc[-1]
    print(f"feature set version : {feats.attrs['feature_set_version']}")
    print(f"close={last['close']:.2f}  EMA50={last['ema_fast']:.2f}  EMA200={last['ema_slow']:.2f}")
    print(f"RSI={last['rsi']:.1f}  ADX={last['adx']:.1f}  ATR={last['atr']:.2f} "
          f"(pct {last['atr_percentile']:.2f})  structure={last['structure']}")

    # ------------------------------------------------------------ 3. context
    banner("3. MACRO CONTEXT")
    now = df.index[-1].to_pydatetime()
    calendar = StaticCalendarProvider([
        EconomicEvent(now + timedelta(minutes=25), "USD", "CPI y/y", IMPACT_HIGH,
                      forecast="3.1%", previous="3.4%"),
        EconomicEvent(now + timedelta(hours=30), "USD", "FOMC Rate Decision", IMPACT_HIGH),
    ])
    news = StaticNewsProvider([
        NewsItem(now - timedelta(hours=2), "Dollar softens ahead of inflation print",
                 "wire", sentiment=0.4, impact="medium", symbols=["XAU/USD"]),
        NewsItem(now - timedelta(hours=5), "Treasury yields ease at the long end",
                 "wire", sentiment=0.3, impact="medium", symbols=["XAU/USD"]),
        NewsItem(now - timedelta(hours=8), "Risk appetite improves in equities",
                 "wire", sentiment=-0.2, impact="low", symbols=["XAU/USD"]),
    ])
    macro = build_macro_context(spec.symbol, now, calendar, news)
    for w in macro.warnings:
        print(f"  ! {w}")

    # ------------------------------------------------------------- 4. signal
    # Pick the most recent bar that actually produced a setup, purely so the full
    # report renders. On the live last bar the honest answer is often NO_TRADE.
    strat = TrendFollowing(cfg)
    from app.regime.detector import detect_regime
    cut = len(feats)
    for i in range(len(feats) - 1, 300, -1):
        prop = strat.evaluate(feats.iloc[i], detect_regime(feats.iloc[i]))
        if prop.direction and not prop.blocked_reason:
            cut = i + 1
            break
    view = feats.iloc[:cut]
    now = view.index[-1].to_pydatetime()
    calendar = StaticCalendarProvider([
        EconomicEvent(now + timedelta(minutes=25), "USD", "CPI y/y", IMPACT_HIGH,
                      forecast="3.1%", previous="3.4%")])
    macro = build_macro_context(spec.symbol, now, calendar, news)
    rep_view = validate_ohlcv(df.iloc[:cut], spec.symbol, tf, env.source, now=now)

    banner(f"4. SIGNAL — bar {view.index[-1]} (CPI release 25 minutes away)")
    account = AccountState(equity=10_000, balance=10_000, peak_equity=10_000)
    sig = generate_signal(features=view, spec=spec, timeframe=tf,
                          strategy=strat, cfg=cfg, risk_cfg=risk_cfg,
                          account=account, htf_features=htf, quality=rep_view, macro=macro, now=now)
    print(sig.to_text())

    banner("5. SAME BAR, EVENT WINDOW CLEARED — note what changes")
    macro2 = build_macro_context(spec.symbol, now, StaticCalendarProvider([]), news)
    sig2 = generate_signal(features=view, spec=spec, timeframe=tf,
                           strategy=strat, cfg=cfg, risk_cfg=risk_cfg,
                           account=account, htf_features=htf, quality=rep_view, macro=macro2, now=now)
    print(f"state={sig2.state.value}  score={sig2.score}  breakdown={sig2.score_breakdown}")
    print(f"entry={sig2.entry_low}-{sig2.entry_high}  stop={sig2.stop}  tp1={sig2.tp1}  tp2={sig2.tp2}")
    print(f"size={sig2.position_size} {sig2.size_unit}  risk={sig2.risk_amount} "
          f"({sig2.risk_pct}%)  costs={sig2.estimated_costs}  max loss={sig2.max_loss_at_stop}")
    print(f"blocks={sig2.risk_blocks}")

    # ---------------------------------------------------------- 6. backtest
    banner("6. BACKTEST (synthetic data — plumbing check only)")
    for name, cls in [("trend_following", TrendFollowing), ("breakout", Breakout),
                      ("mean_reversion", MeanReversion)]:
        c = StrategyConfig(strategy_id=name)
        res = run_backtest(df, spec, cls, c, risk_cfg, tf, resample(df, "4h"))
        m = summarize(res, tf, risk_cfg.account_equity)
        print(f"\n--- {name} ---")
        for k in ("trades", "total_return_pct", "max_drawdown_pct", "sharpe", "sortino",
                  "win_rate_pct", "profit_factor", "expectancy_r", "total_costs",
                  "cost_pct_of_gross", "exposure_pct"):
            if k in m:
                print(f"  {k:22s}: {m[k]}")
        if m.get("skipped_reasons"):
            top = list(m["skipped_reasons"].items())[:3]
            print(f"  top skip reasons      : {top}")

    # ------------------------------------------------------ 7. walk-forward
    banner("7. WALK-FORWARD VALIDATION (out-of-sample only)")
    wf = walk_forward(df, spec, TrendFollowing, StrategyConfig(), risk_cfg,
                      param_grid={"adx_min": [18, 22, 26], "atr_stop_multiple": [1.5, 2.0, 2.5]},
                      timeframe=tf, train_bars=2500, test_bars=700)
    for k, v in wf.summary.items():
        if k != "param_stability":
            print(f"  {k:22s}: {v}")
    for p, info in wf.summary.get("param_stability", {}).items():
        print(f"  param {p:16s}: {info['values']} -> {info['verdict']}")

    # ------------------------------------------------------- 8. monte carlo
    banner("8. MONTE CARLO ROBUSTNESS")
    if len(wf.oos_trades):
        for shock in (0.0, 25.0):
            mc = monte_carlo(wf.oos_trades["net_pnl"], risk_cfg.account_equity,
                             n_runs=2000, cost_shock_pct=shock)
            print(f"\n  cost shock +{shock:.0f}%:")
            for k, v in mc.items():
                if k != "interpretation":
                    print(f"    {k:26s}: {v}")
        print(f"\n  {mc['interpretation']}")
    else:
        print("  no out-of-sample trades to resample")

    # ------------------------------------------------------ 9. paper trading
    banner("9. PAPER TRADING")
    broker = PaperBroker(10_000)
    if sig2.direction and sig2.position_size:
        pos = broker.open(spec, sig2.direction, sig2.position_size, float(view.iloc[-1]["close"]),
                          sig2.stop, sig2.tp1, sig2.tp2, sig2.risk_amount, signal_id="demo")
        print(f"opened {pos.id}: {pos.direction} {pos.size} lots @ {pos.entry_price:.2f} "
              f"(entry cost {pos.costs:.2f})")
        px = sig2.tp1
        broker.check_exits({spec.symbol: px}, {spec.symbol: spec})
        if broker.positions:
            broker.close(pos.id, px, spec, "manual_at_tp1")
        print(broker.report())
        print(f"audit log: {[a.action for a in broker.audit]}")

    banner("REMINDER")
    print("Synthetic data. No conclusion about any strategy can be drawn from the numbers above.\n"
          "Next: plug a real provider, re-run walk-forward on 2+ years of real data across\n"
          "several regimes, then paper trade for months before the word 'live' comes up.")


if __name__ == "__main__":
    main()
