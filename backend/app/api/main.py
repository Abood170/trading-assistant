"""
REST API.

Run:  uvicorn app.api.main:app --reload   (from backend/)
Docs: http://localhost:8000/docs

Read-only market/analysis endpoints plus paper trading. There is deliberately
NO live-order endpoint in this file — adding one is a separate, gated project.
"""
from __future__ import annotations

import os
from datetime import datetime, timezone
from typing import List, Optional

from fastapi import Depends, FastAPI, HTTPException, Query
from pydantic import BaseModel, Field

from ..backtesting.engine import run_backtest
from ..backtesting.metrics import summarize
from ..backtesting.validation import monte_carlo, walk_forward
from ..config.settings import INSTRUMENTS, RiskConfig, StrategyConfig
from ..data.base import resample
from ..data.context import build_macro_context
from ..data.providers import SyntheticProvider
from ..data.quality import validate_ohlcv
from ..features.engine import compute_features
from ..portfolio.paper import PaperBroker
from ..regime.detector import detect_regime
from ..risk.engine import AccountState
from ..signals.generator import generate_signal
from ..strategies.rule_based import STRATEGY_REGISTRY

app = FastAPI(
    title="Multi-Asset Decision Support API",
    version="0.1.0",
    description=("Research and decision-support only. No autonomous execution. "
                 "Outputs are trade CANDIDATES with evidence, never advice."),
)

# In production: read provider config from env, wire a real provider per market.
PROVIDERS = {"crypto": SyntheticProvider(seed=1, start_price=60000, vol=0.006, market="crypto"),
             "forex": SyntheticProvider(seed=2, start_price=1.09, vol=0.0012, market="forex"),
             "gold": SyntheticProvider(seed=3, start_price=2400, vol=0.0035, market="gold")}
BROKER = PaperBroker(float(os.getenv("PAPER_STARTING_BALANCE", "10000")))


def _spec(symbol: str):
    spec = INSTRUMENTS.get(symbol.upper())
    if spec is None:
        raise HTTPException(404, f"unknown symbol '{symbol}'. Known: {list(INSTRUMENTS)}")
    return spec


def _load(symbol: str, timeframe: str, limit: int = 3000):
    spec = _spec(symbol)
    env = PROVIDERS[spec.market.value].fetch_ohlcv(spec.symbol, timeframe, limit)
    rep = validate_ohlcv(env.frame, spec.symbol, timeframe, env.source)
    return spec, env.frame, rep


# ----------------------------------------------------------------- markets
@app.get("/api/markets")
def list_markets():
    return [{"symbol": s.symbol, "market": s.market.value, "quote": s.quote_currency,
             "max_leverage": s.max_leverage, "min_size": s.min_size,
             "spread_points": s.typical_spread_points} for s in INSTRUMENTS.values()]


@app.get("/api/markets/{symbol}/candles")
def candles(symbol: str, timeframe: str = "1h", limit: int = Query(500, le=5000)):
    spec, df, rep = _load(symbol, timeframe, limit)
    return {"symbol": spec.symbol, "timeframe": timeframe,
            "data_quality": {"ok": rep.ok, "issues": rep.summary(), "age_seconds": rep.age_seconds},
            "candles": [{"ts": ts.isoformat(), **{c: float(r[c]) for c in
                        ("open", "high", "low", "close", "volume")}}
                        for ts, r in df.tail(limit).iterrows()]}


@app.get("/api/markets/{symbol}/indicators")
def indicators(symbol: str, timeframe: str = "1h"):
    spec, df, rep = _load(symbol, timeframe)
    f = compute_features(df, StrategyConfig(), timeframe)
    row = f.iloc[-1]
    regime = detect_regime(row)
    keys = ["close", "ema_entry", "ema_fast", "ema_slow", "rsi", "macd", "macd_signal",
            "macd_hist", "adx", "plus_di", "minus_di", "atr", "atr_pct", "atr_percentile",
            "bb_upper", "bb_lower", "bb_pos", "bb_width", "stoch_k", "stoch_d", "roc"]
    return {"symbol": spec.symbol, "timeframe": timeframe,
            "ts": f.index[-1].isoformat(),
            "feature_set_version": f.attrs["feature_set_version"],
            "data_quality": rep.summary(),
            "indicators": {k: (None if row.get(k) is None or row.get(k) != row.get(k)
                               else round(float(row[k]), 6)) for k in keys},
            "structure": str(row.get("structure")),
            "regime": regime.as_dict()}


@app.get("/api/economic-calendar")
def calendar(symbol: str = "XAU/USD"):
    ctx = build_macro_context(symbol, datetime.now(timezone.utc))
    return {"symbol": symbol, "context": ctx.as_dict(), "warnings": ctx.warnings,
            "note": "wire a real calendar provider in app/data/context.py"}


# ----------------------------------------------------------------- signals
class SignalRequest(BaseModel):
    symbol: str = "XAU/USD"
    timeframe: str = "1h"
    strategy: str = "trend_following"
    htf: Optional[str] = "4h"
    risk_pct: float = Field(1.0, ge=0.1, le=2.0)
    account_equity: float = 10_000


@app.post("/api/signals/generate")
def create_signal(req: SignalRequest):
    if req.strategy not in STRATEGY_REGISTRY:
        raise HTTPException(400, f"unknown strategy. Known: {list(STRATEGY_REGISTRY)}")
    spec, df, rep = _load(req.symbol, req.timeframe)
    cfg = StrategyConfig(strategy_id=req.strategy)
    risk_cfg = RiskConfig(account_equity=req.account_equity, risk_per_trade_pct=req.risk_pct)
    feats = compute_features(df, cfg, req.timeframe)
    htf = compute_features(resample(df, req.htf), cfg, req.htf) if req.htf else None
    account = AccountState(equity=req.account_equity, balance=req.account_equity,
                           peak_equity=req.account_equity,
                           open_positions=[{"symbol": p.symbol, "direction": p.direction,
                                            "risk_amount": p.risk_amount}
                                           for p in BROKER.positions.values()])
    macro = build_macro_context(spec.symbol, datetime.now(timezone.utc))
    sig = generate_signal(features=feats, spec=spec, timeframe=req.timeframe,
                          strategy=STRATEGY_REGISTRY[req.strategy](cfg), cfg=cfg,
                          risk_cfg=risk_cfg, account=account, htf_features=htf,
                          quality=rep, macro=macro)
    return sig.to_dict()


# ----------------------------------------------------------------- backtests
class BacktestRequest(BaseModel):
    symbol: str = "XAU/USD"
    timeframe: str = "1h"
    strategy: str = "trend_following"
    bars: int = Field(4000, le=20000)
    account_equity: float = 10_000
    risk_pct: float = 1.0
    walk_forward_test: bool = False


@app.post("/api/backtests")
def backtest(req: BacktestRequest):
    if req.strategy not in STRATEGY_REGISTRY:
        raise HTTPException(400, "unknown strategy")
    spec, df, _ = _load(req.symbol, req.timeframe, req.bars)
    cfg = StrategyConfig(strategy_id=req.strategy)
    risk_cfg = RiskConfig(account_equity=req.account_equity, risk_per_trade_pct=req.risk_pct)
    res = run_backtest(df, spec, STRATEGY_REGISTRY[req.strategy], cfg, risk_cfg,
                       req.timeframe, resample(df, "4h"))
    out = {"config": res.config, "metrics": summarize(res, req.timeframe, req.account_equity),
           "equity_curve": [{"ts": t.isoformat(), "equity": round(float(v), 2)}
                            for t, v in res.equity_curve.iloc[::10].items()],
           "trades": res.trades_frame().to_dict("records")[-100:]}
    if req.walk_forward_test:
        wf = walk_forward(df, spec, STRATEGY_REGISTRY[req.strategy], cfg, risk_cfg,
                          {"adx_min": [18, 22, 26]}, req.timeframe)
        out["walk_forward"] = wf.summary
        if len(wf.oos_trades):
            out["monte_carlo"] = monte_carlo(wf.oos_trades["net_pnl"], req.account_equity)
    out["warning"] = ("In-sample metrics are a hypothesis, not evidence. "
                      "Only walk_forward out-of-sample numbers carry weight.")
    return out


# ----------------------------------------------------------------- paper
class PaperOrder(BaseModel):
    symbol: str
    direction: str
    size: float
    price: float
    stop: float
    tp1: float
    tp2: float
    risk_amount: float
    signal_id: Optional[str] = None


@app.post("/api/paper/orders")
def paper_order(order: PaperOrder):
    spec = _spec(order.symbol)
    if order.direction not in ("long", "short"):
        raise HTTPException(400, "direction must be 'long' or 'short'")
    pos = BROKER.open(spec, order.direction, order.size, order.price, order.stop,
                      order.tp1, order.tp2, order.risk_amount, order.signal_id)
    return pos.__dict__


@app.get("/api/paper/portfolio")
def paper_portfolio():
    return {**BROKER.report(), "exposure": BROKER.exposure()}


@app.get("/api/paper/positions")
def paper_positions():
    return [p.__dict__ for p in BROKER.positions.values()]


@app.get("/api/paper/trades")
def paper_trades():
    return BROKER.closed


@app.get("/api/risk/status")
def risk_status():
    cfg = RiskConfig()
    return {"limits": cfg.__dict__, "open_positions": len(BROKER.positions),
            "open_risk": round(sum(p.risk_amount for p in BROKER.positions.values()), 2),
            "exposure": BROKER.exposure()}


@app.get("/api/audit/logs")
def audit(limit: int = 200):
    return [{"ts": a.ts.isoformat(), "action": a.action, **a.detail}
            for a in BROKER.audit[-limit:]]


@app.get("/api/health")
def health():
    return {"status": "ok", "live_trading_enabled": False,
            "disclaimer": "Decision support only. Not financial advice."}
