"""
Signal generator.

Pipeline (order matters and is enforced):
    data quality -> features -> regime -> strategy evidence -> MTF alignment
    -> macro/news context -> scoring -> levels & R:R -> position sizing
    -> RISK ENGINE (final authority) -> Signal

The risk engine runs LAST and can only downgrade. There is no path in this file
that turns a blocked candidate back into a tradeable one.
"""
from __future__ import annotations

from datetime import datetime, timezone
from typing import Optional

import pandas as pd

from ..config.settings import InstrumentSpec, RiskConfig, StrategyConfig
from ..data.context import MacroContext
from ..data.quality import DataQualityReport
from ..regime.detector import detect_regime
from ..risk.engine import AccountState, validate_trade
from ..risk.sizing import calculate_position_size
from ..strategies.base import Evidence, Strategy
from .schemas import Signal, SignalState

# Category caps: no single dimension can dominate the score.
CATEGORY_CAPS = {"trend": 30, "momentum": 20, "structure": 25,
                 "volatility": 15, "macro": 10, "sentiment": 5, "risk": 10}


def _score(proposal) -> tuple[int, dict]:
    """Cap each category, then net supporting against contradicting."""
    pos, neg = {}, {}
    for e in proposal.supporting:
        pos[e.category] = pos.get(e.category, 0) + e.weight
    for e in proposal.contradicting:
        neg[e.category] = neg.get(e.category, 0) + e.weight
    breakdown = {}
    for cat, cap in CATEGORY_CAPS.items():
        val = min(pos.get(cat, 0), cap) - min(neg.get(cat, 0), cap)
        if pos.get(cat) or neg.get(cat):
            breakdown[cat] = int(val)
    total = int(max(0, min(100, sum(breakdown.values()))))
    return total, breakdown


def _state_from_score(score: int, direction: str, cfg: StrategyConfig) -> SignalState:
    if score >= cfg.strong_score:
        return SignalState.STRONG_BUY_CANDIDATE if direction == "long" else SignalState.STRONG_SELL_CANDIDATE
    if score >= cfg.entry_score:
        return SignalState.BUY_CANDIDATE if direction == "long" else SignalState.SELL_CANDIDATE
    return SignalState.HOLD


def generate_signal(*, features: pd.DataFrame, spec: InstrumentSpec, timeframe: str,
                    strategy: Strategy, cfg: StrategyConfig, risk_cfg: RiskConfig,
                    account: AccountState,
                    htf_features: Optional[pd.DataFrame] = None,
                    quality: Optional[DataQualityReport] = None,
                    macro: Optional[MacroContext] = None,
                    quote_to_account_rate: float = 1.0,
                    now: Optional[datetime] = None) -> Signal:
    now = now or datetime.now(timezone.utc)
    row = features.iloc[-1]
    ts = features.index[-1]

    sig = Signal(
        symbol=spec.symbol, market=spec.market.value, timeframe=timeframe,
        strategy_id=strategy.strategy_id, strategy_version=strategy.version,
        generated_at=now, state=SignalState.HOLD,
        data_source=(quality.source if quality else "unknown"),
        data_timestamp=ts.to_pydatetime() if hasattr(ts, "to_pydatetime") else ts,
        data_age_seconds=(quality.age_seconds if quality else None),
        data_quality=(quality.summary() if quality else "unchecked"),
    )

    # ---- 1. data quality is a hard precondition -------------------------------
    if quality is not None and not quality.ok:
        sig.state = SignalState.NO_TRADE
        sig.risk_blocks = [f"DATA_QUALITY: {quality.summary()}"]
        sig.invalidation = "Resolve the data issue and re-run; no analysis is valid on bad data."
        return sig

    # ---- 2. regime ------------------------------------------------------------
    regime = detect_regime(row)
    sig.regime = regime.as_dict()

    # ---- 3. higher-timeframe alignment ---------------------------------------
    htf_row = None
    if htf_features is not None and len(htf_features):
        aligned = htf_features[htf_features.index <= ts]
        if len(aligned):
            htf_row = aligned.iloc[-1]
            htf_regime = detect_regime(htf_row)
            sig.mtf_alignment = {
                "htf_regime": htf_regime.primary.value,
                "htf_structure": str(htf_row.get("structure")),
                "htf_close_vs_ema_slow": ("above" if htf_row["close"] > htf_row.get("ema_slow", 0) else "below"),
            }

    # ---- 4. strategy evidence -------------------------------------------------
    proposal = strategy.evaluate(row, regime, htf_row)
    if proposal.blocked_reason or proposal.direction is None:
        sig.state = SignalState.NO_TRADE
        sig.risk_blocks = [f"STRATEGY: {proposal.blocked_reason or 'no setup'}"]
        sig.supporting = [e.__dict__ for e in proposal.supporting]
        sig.contradicting = [e.__dict__ for e in proposal.contradicting]
        return sig

    # ---- 5. macro / news as capped evidence ----------------------------------
    minutes_to_event = None
    if macro is not None:
        sig.macro_context = macro.as_dict()
        sig.news_warnings = list(macro.warnings)
        minutes_to_event = macro.minutes_to_high_impact
        if minutes_to_event is not None and abs(minutes_to_event) <= 240:
            proposal.contradicting.append(Evidence(
                "macro", f"High-impact event within {abs(minutes_to_event):.0f} minutes — "
                         f"event risk overrides technical structure", 10))
        if macro.news_sentiment is not None and macro.news_count >= 3:
            s = macro.news_sentiment
            agrees = (s > 0.15 and proposal.direction == "long") or (s < -0.15 and proposal.direction == "short")
            opposes = (s < -0.15 and proposal.direction == "long") or (s > 0.15 and proposal.direction == "short")
            if agrees:
                proposal.supporting.append(Evidence("sentiment", f"News sentiment ({s:+.2f}) leans with the setup", 5, s))
            elif opposes:
                proposal.contradicting.append(Evidence("sentiment", f"News sentiment ({s:+.2f}) leans against the setup", 5, s))

    # ---- 6. levels and R:R ----------------------------------------------------
    entry = float(row["close"])
    atr_v = float(row["atr"])
    stop = float(proposal.stop)
    risk_dist = abs(entry - stop)
    if risk_dist <= 0:
        sig.state = SignalState.NO_TRADE
        sig.risk_blocks = ["LEVELS: invalid stop distance"]
        return sig

    sign = 1 if proposal.direction == "long" else -1
    tp1 = entry + sign * cfg.tp1_r * risk_dist
    tp2 = entry + sign * cfg.tp2_r * risk_dist
    # entry zone: half-ATR band around the reference close (limit-order friendly)
    zone = 0.25 * atr_v
    sig.entry_low = round(entry - zone, spec.price_decimals)
    sig.entry_high = round(entry + zone, spec.price_decimals)
    sig.stop = round(stop, spec.price_decimals)
    sig.tp1 = round(tp1, spec.price_decimals)
    sig.tp2 = round(tp2, spec.price_decimals)
    sig.risk_reward_tp1 = round(cfg.tp1_r, 2)
    sig.risk_reward_tp2 = round(cfg.tp2_r, 2)
    sig.direction = proposal.direction
    sig.invalidation = proposal.invalidation

    # ---- 7. scoring -----------------------------------------------------------
    score, breakdown = _score(proposal)
    sig.score = score
    sig.score_breakdown = breakdown
    sig.supporting = [e.__dict__ for e in proposal.supporting]
    sig.contradicting = [e.__dict__ for e in proposal.contradicting]

    # ---- 8. sizing ------------------------------------------------------------
    risk_pct = risk_cfg.risk_per_trade_pct
    if regime.primary.value in ("unstable", "high_volatility") or regime.volatility.value == "high_volatility":
        risk_pct = risk_pct / 2
    sizing = calculate_position_size(spec, entry, stop, risk_cfg, risk_pct, quote_to_account_rate)
    sig.position_size = sizing.size
    sig.size_unit = sizing.size_unit
    sig.notional = sizing.notional
    sig.risk_amount = sizing.risk_amount
    sig.risk_pct = round(risk_pct, 3)
    sig.estimated_costs = sizing.est_costs
    sig.max_loss_at_stop = sizing.max_loss
    sig.leverage_used = sizing.leverage_used

    # ---- 9. risk engine has the final word -----------------------------------
    spread_price_units = spec.typical_spread_points * spec.tick_size
    decision = validate_trade(
        spec=spec, direction=proposal.direction, entry=entry, stop=stop,
        rr=cfg.tp1_r, sizing=sizing, account=account, cfg=risk_cfg,
        data_age_seconds=(quality.age_seconds if quality else 0.0),
        data_quality_ok=(quality.ok if quality else True),
        current_spread_price_units=spread_price_units, atr=atr_v,
        regime=regime.primary.value, minutes_to_high_impact_event=minutes_to_event,
        in_session=(int(ts.hour) in spec.session_hours_utc), now=now,
    )
    sig.risk_blocks = decision.blocks
    sig.news_warnings.extend(decision.warnings)

    if not decision.approved:
        sig.state = SignalState.HIGH_RISK if any(b.startswith(("EVENT", "SPREAD", "REGIME"))
                                                 for b in decision.blocks) else SignalState.NO_TRADE
        return sig

    sig.state = _state_from_score(score, proposal.direction, cfg)
    return sig
