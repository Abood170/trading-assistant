"""
Position sizing.

One rule, three implementations: risk a fixed fraction of equity between entry
and stop, then round DOWN to the instrument's size step. Size is never increased
because of a winning streak — `RiskConfig.allow_martingale` exists only so the
test-suite can assert it stays False.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Optional

from ..config.settings import InstrumentSpec, MarketType, RiskConfig


@dataclass
class SizingResult:
    size: float                 # lots (fx/gold) or base units (crypto)
    size_unit: str
    notional: float
    risk_amount: float          # currency risked between entry and stop
    est_costs: float            # spread + commission + slippage, round trip
    max_loss: float             # risk_amount + costs
    margin_required: float
    leverage_used: float
    notes: list
    ok: bool = True
    reason: Optional[str] = None


def _round_down_step(value: float, step: float) -> float:
    if step <= 0:
        return value
    return math.floor(value / step + 1e-9) * step


def pip_value_per_lot(spec: InstrumentSpec, price: float,
                      account_ccy: str = "USD",
                      quote_to_account_rate: float = 1.0) -> float:
    """
    Value of one pip for one standard lot, in account currency.

    quote_to_account_rate converts 1 unit of the quote currency into the account
    currency. For USD-quoted pairs with a USD account it is 1.0. For USD/JPY with
    a USD account it is 1/price. Pass it explicitly — never assume.
    """
    raw = spec.pip_size * spec.contract_size          # in quote currency
    return raw * quote_to_account_rate


def calculate_position_size(spec: InstrumentSpec, entry: float, stop: float,
                            risk_cfg: RiskConfig,
                            risk_pct: Optional[float] = None,
                            quote_to_account_rate: float = 1.0,
                            leverage: float = 1.0) -> SizingResult:
    notes = []
    risk_pct = min(risk_pct if risk_pct is not None else risk_cfg.risk_per_trade_pct,
                   risk_cfg.max_risk_per_trade_pct)
    risk_budget = risk_cfg.account_equity * risk_pct / 100.0
    stop_distance = abs(entry - stop)

    if stop_distance <= 0:
        return SizingResult(0, "", 0, 0, 0, 0, 0, 0, notes, ok=False,
                            reason="stop distance is zero")
    if leverage > spec.max_leverage:
        notes.append(f"requested leverage {leverage}x capped to instrument max {spec.max_leverage}x")
        leverage = spec.max_leverage

    if spec.market == MarketType.CRYPTO:
        # size in base units; risk = qty * stop_distance (quote ccy ~ USD)
        qty = risk_budget / stop_distance
        qty = _round_down_step(qty, spec.size_step)
        if qty < spec.min_size:
            return SizingResult(0, "units", 0, 0, 0, 0, 0, 0, notes, ok=False,
                                reason=f"computed size {qty} below exchange minimum {spec.min_size}")
        notional = qty * entry
        spread_cost = qty * spec.typical_spread_points * spec.tick_size
        slip_cost = qty * spec.slippage_points * spec.tick_size * 2
        fee_cost = notional * (spec.taker_fee_bps / 10_000) * 2
        est_costs = spread_cost + slip_cost + fee_cost
        risk_amount = qty * stop_distance
        margin = notional / max(leverage, 1.0)
        size_unit = "units"
    else:
        # forex / gold: size in lots
        pip_val = pip_value_per_lot(spec, entry, risk_cfg.account_currency, quote_to_account_rate)
        stop_pips = stop_distance / spec.pip_size
        if stop_pips <= 0 or pip_val <= 0:
            return SizingResult(0, "lots", 0, 0, 0, 0, 0, 0, notes, ok=False,
                                reason="invalid pip distance or pip value")
        lots = risk_budget / (stop_pips * pip_val)
        lots = _round_down_step(lots, spec.size_step)
        if lots < spec.min_size:
            return SizingResult(0, "lots", 0, 0, 0, 0, 0, 0, notes, ok=False,
                                reason=f"computed size {lots:.4f} lots below broker minimum "
                                       f"{spec.min_size} — reduce stop distance or raise equity")
        notional = lots * spec.contract_size * entry * quote_to_account_rate
        spread_cost = lots * (spec.typical_spread_points * spec.tick_size / spec.pip_size) * pip_val
        slip_cost = lots * (spec.slippage_points * spec.tick_size / spec.pip_size) * pip_val * 2
        fee_cost = lots * spec.commission_per_lot * 2
        est_costs = spread_cost + slip_cost + fee_cost
        risk_amount = lots * stop_pips * pip_val
        margin = notional / max(leverage, 1.0)
        size_unit = "lots"
        notes.append(f"stop distance = {stop_pips:.1f} pips, pip value = {pip_val:.2f} "
                     f"{risk_cfg.account_currency}/lot")
        qty = lots

    max_loss = risk_amount + est_costs
    if max_loss > risk_cfg.account_equity * risk_cfg.max_risk_per_trade_pct / 100.0:
        notes.append("costs push total loss above the per-trade ceiling — size reduced one step")
        qty = _round_down_step(qty - spec.size_step, spec.size_step)
        if qty < spec.min_size:
            return SizingResult(0, size_unit, 0, 0, 0, 0, 0, 0, notes, ok=False,
                                reason="cannot size the trade within the risk ceiling once costs are included")
        scale = qty / (risk_amount / stop_distance) if spec.market == MarketType.CRYPTO else None
        risk_amount *= 0.99 if scale is None else scale
        max_loss = risk_amount + est_costs

    lev_used = (notional / risk_cfg.account_equity) if risk_cfg.account_equity else 0.0
    if lev_used > 1.0:
        notes.append(f"position notional is {lev_used:.2f}x account equity — leveraged exposure")

    return SizingResult(size=round(qty, 8), size_unit=size_unit, notional=round(notional, 2),
                        risk_amount=round(risk_amount, 2), est_costs=round(est_costs, 2),
                        max_loss=round(max_loss, 2), margin_required=round(margin, 2),
                        leverage_used=round(lev_used, 2), notes=notes)
