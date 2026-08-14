"""
Event-driven backtester.

Three rules that make the numbers mean something:

1. NO LOOK-AHEAD. A signal computed from the close of bar i is executed at the
   OPEN of bar i+1. The engine physically cannot see bar i+1 when deciding.
2. NO FREE TRADES. Spread, slippage, commission/fees and swap/funding are
   charged on every position. Zero-cost mode is not available.
3. PESSIMISTIC FILLS. If a bar's range touches both stop and target, the STOP
   is assumed to have hit first. Intrabar sequence is unknowable from OHLC.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from datetime import timedelta
from typing import Dict, List, Optional

import numpy as np
import pandas as pd

from ..config.settings import InstrumentSpec, MarketType, RiskConfig, StrategyConfig
from ..features.engine import compute_features
from ..regime.detector import detect_regime
from ..risk.sizing import calculate_position_size
from ..strategies.base import Strategy


@dataclass
class Trade:
    symbol: str
    direction: str
    entry_time: pd.Timestamp
    entry_price: float
    size: float
    stop: float
    tp1: float
    tp2: float
    risk_amount: float
    exit_time: Optional[pd.Timestamp] = None
    exit_price: Optional[float] = None
    exit_reason: str = ""
    gross_pnl: float = 0.0
    costs: float = 0.0
    net_pnl: float = 0.0
    bars_held: int = 0
    score: int = 0
    regime: str = ""

    @property
    def r_multiple(self) -> float:
        return 0.0 if self.risk_amount <= 0 else self.net_pnl / self.risk_amount


@dataclass
class BacktestResult:
    trades: List[Trade] = field(default_factory=list)
    equity_curve: pd.Series = field(default_factory=lambda: pd.Series(dtype=float))
    config: Dict = field(default_factory=dict)
    skipped: Dict[str, int] = field(default_factory=dict)
    open_at_end: Optional[Trade] = None

    def trades_frame(self) -> pd.DataFrame:
        if not self.trades:
            return pd.DataFrame()
        rows = []
        for t in self.trades:
            d = t.__dict__.copy()
            d["r_multiple"] = t.r_multiple
            rows.append(d)
        return pd.DataFrame(rows)


def _value_per_price_unit(spec: InstrumentSpec, size: float,
                          quote_to_account_rate: float = 1.0) -> float:
    """How much account currency 1.0 of price movement is worth for this size."""
    if spec.market == MarketType.CRYPTO:
        return size                                   # size is in base units
    return size * spec.contract_size * quote_to_account_rate


def run_backtest(df: pd.DataFrame, spec: InstrumentSpec, strategy_cls, cfg: StrategyConfig,
                 risk_cfg: RiskConfig, timeframe: str = "1h",
                 htf_df: Optional[pd.DataFrame] = None,
                 quote_to_account_rate: float = 1.0,
                 warmup: int = 250) -> BacktestResult:
    feats = compute_features(df, cfg, timeframe)
    htf_feats = compute_features(htf_df, cfg, "4h") if htf_df is not None else None

    strategy: Strategy = strategy_cls(cfg)
    equity = risk_cfg.account_equity
    peak = equity
    open_trade: Optional[Trade] = None
    pending: Optional[dict] = None
    trades: List[Trade] = []
    curve = []
    skipped: Dict[str, int] = {}

    def skip(reason: str):
        skipped[reason] = skipped.get(reason, 0) + 1

    idx = feats.index
    for i in range(warmup, len(feats)):
        bar = feats.iloc[i]
        ts = idx[i]

        # ---------------- execute anything decided on the previous bar --------
        if pending is not None and open_trade is None:
            side = pending["direction"]
            slip = spec.slippage_points * spec.tick_size
            half_spread = spec.typical_spread_points * spec.tick_size / 2
            fill = bar["open"] + (half_spread + slip if side == "long" else -(half_spread + slip))
            size = pending["size"]
            vpu = _value_per_price_unit(spec, size, quote_to_account_rate)
            entry_cost = (half_spread + slip) * vpu
            if spec.market == MarketType.CRYPTO:
                entry_cost += fill * size * spec.taker_fee_bps / 10_000
            else:
                entry_cost += size * spec.commission_per_lot
            open_trade = Trade(
                symbol=spec.symbol, direction=side, entry_time=ts, entry_price=fill,
                size=size, stop=pending["stop"], tp1=pending["tp1"], tp2=pending["tp2"],
                risk_amount=pending["risk_amount"], costs=entry_cost,
                score=pending["score"], regime=pending["regime"])
            pending = None

        # ---------------- manage the open position ---------------------------
        if open_trade is not None:
            t = open_trade
            t.bars_held += 1
            vpu = _value_per_price_unit(spec, t.size, quote_to_account_rate)
            hit_stop = bar["low"] <= t.stop if t.direction == "long" else bar["high"] >= t.stop
            hit_tp = bar["high"] >= t.tp2 if t.direction == "long" else bar["low"] <= t.tp2

            exit_price = exit_reason = None
            if hit_stop:                       # pessimistic: stop wins ties
                exit_price, exit_reason = t.stop, "stop_loss"
            elif hit_tp:
                exit_price, exit_reason = t.tp2, "take_profit"
            elif t.bars_held >= cfg.max_bars_in_trade:
                exit_price, exit_reason = float(bar["close"]), "time_stop"

            # carry cost (swap / funding) per calendar day held
            bar_minutes = (idx[i] - idx[i - 1]).total_seconds() / 60 if i else 60
            days = bar_minutes / (60 * 24)
            if spec.market == MarketType.CRYPTO:
                t.costs += abs(bar["close"] * t.size) * (spec.funding_bps_per_8h / 10_000) * (bar_minutes / 480)
            else:
                swap = spec.swap_long_per_lot_per_day if t.direction == "long" else spec.swap_short_per_lot_per_day
                t.costs -= swap * t.size * days     # negative swap = cost

            if exit_price is not None:
                slip = spec.slippage_points * spec.tick_size
                half_spread = spec.typical_spread_points * spec.tick_size / 2
                fill = exit_price - (half_spread + slip) if t.direction == "long" else exit_price + (half_spread + slip)
                exit_cost = (half_spread + slip) * vpu
                if spec.market == MarketType.CRYPTO:
                    exit_cost += fill * t.size * spec.taker_fee_bps / 10_000
                else:
                    exit_cost += t.size * spec.commission_per_lot
                t.costs += exit_cost
                direction = 1 if t.direction == "long" else -1
                t.gross_pnl = (fill - t.entry_price) * direction * vpu
                t.net_pnl = t.gross_pnl - t.costs
                t.exit_time, t.exit_price, t.exit_reason = ts, fill, exit_reason
                equity += t.net_pnl
                peak = max(peak, equity)
                trades.append(t)
                open_trade = None

        curve.append((ts, equity))

        # ---------------- decide for the NEXT bar ----------------------------
        if open_trade is not None or pending is not None:
            continue
        if equity <= 0:
            break
        dd = (peak - equity) / peak * 100 if peak > 0 else 0
        if dd >= risk_cfg.max_drawdown_pct:
            skip("max_drawdown_halt")
            continue

        regime = detect_regime(bar)
        htf_row = None
        if htf_feats is not None:
            prior = htf_feats[htf_feats.index <= ts]
            if len(prior):
                htf_row = prior.iloc[-1]

        proposal = strategy.evaluate(bar, regime, htf_row)
        if proposal.blocked_reason or proposal.direction is None:
            skip(proposal.blocked_reason or "no_setup")
            continue

        from ..signals.generator import _score, _state_from_score
        score, _ = _score(proposal)
        state = _state_from_score(score, proposal.direction, cfg)
        if state.value.endswith("CANDIDATE") is False:
            skip(f"score_below_threshold({score})")
            continue

        live_risk_cfg = RiskConfig(**{**risk_cfg.__dict__, "account_equity": equity})
        risk_pct = risk_cfg.risk_per_trade_pct
        if regime.volatility.value == "high_volatility":
            risk_pct /= 2
        sizing = calculate_position_size(spec, float(bar["close"]), float(proposal.stop),
                                         live_risk_cfg, risk_pct, quote_to_account_rate)
        if not sizing.ok:
            skip(f"sizing:{sizing.reason}")
            continue
        if int(ts.hour) not in spec.session_hours_utc:
            skip("outside_session")
            continue
        spread_ratio = (spec.typical_spread_points * spec.tick_size) / bar["atr"]
        if spread_ratio > risk_cfg.max_spread_multiple_of_atr:
            skip("spread_too_wide")
            continue

        risk_dist = abs(float(bar["close"]) - float(proposal.stop))
        sign = 1 if proposal.direction == "long" else -1
        pending = {
            "direction": proposal.direction, "size": sizing.size,
            "stop": float(proposal.stop),
            "tp1": float(bar["close"]) + sign * cfg.tp1_r * risk_dist,
            "tp2": float(bar["close"]) + sign * cfg.tp2_r * risk_dist,
            "risk_amount": sizing.risk_amount, "score": score,
            "regime": regime.primary.value,
        }

    curve_s = pd.Series(dict(curve)).astype(float) if curve else pd.Series(dtype=float)
    return BacktestResult(
        trades=trades, equity_curve=curve_s, skipped=skipped, open_at_end=open_trade,
        config={
            "symbol": spec.symbol, "market": spec.market.value, "timeframe": timeframe,
            "strategy": f"{strategy.strategy_id}@{strategy.version}",
            "strategy_params": cfg.__dict__,
            "cost_model": {
                "spread_points": spec.typical_spread_points,
                "slippage_points": spec.slippage_points,
                "taker_fee_bps": spec.taker_fee_bps,
                "commission_per_lot": spec.commission_per_lot,
                "swap_long": spec.swap_long_per_lot_per_day,
                "swap_short": spec.swap_short_per_lot_per_day,
                "funding_bps_per_8h": spec.funding_bps_per_8h,
            },
            "period": [str(feats.index[0]), str(feats.index[-1])],
            "bars": int(len(feats)),
        },
    )
