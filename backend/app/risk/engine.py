"""
Centralised risk engine.

This is the only component allowed to approve a trade candidate. It can only
downgrade a signal, never upgrade one. Every check returns a named block so the
user sees exactly which limit stopped the trade.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Dict, List, Optional

from ..config.settings import InstrumentSpec, RiskConfig
from .sizing import SizingResult


@dataclass
class AccountState:
    equity: float
    balance: float
    realized_pnl_today: float = 0.0
    realized_pnl_week: float = 0.0
    peak_equity: Optional[float] = None
    open_positions: List[dict] = field(default_factory=list)   # {symbol, direction, risk_amount, exposure}

    @property
    def drawdown_pct(self) -> float:
        peak = self.peak_equity or self.equity
        return 0.0 if peak <= 0 else max(0.0, (peak - self.equity) / peak * 100)

    @property
    def open_risk(self) -> float:
        return sum(p.get("risk_amount", 0.0) for p in self.open_positions)


@dataclass
class RiskDecision:
    approved: bool
    blocks: List[str] = field(default_factory=list)
    warnings: List[str] = field(default_factory=list)
    risk_pct_allowed: float = 0.0


# Currency exposure map — used for correlation warnings.
EXPOSURE_MAP = {
    "BTC/USDT": {"CRYPTO": 1.0, "USD": -1.0},
    "ETH/USDT": {"CRYPTO": 1.0, "USD": -1.0},
    "XAU/USD": {"GOLD": 1.0, "USD": -1.0},
    "EUR/USD": {"EUR": 1.0, "USD": -1.0},
    "GBP/USD": {"GBP": 1.0, "USD": -1.0},
    "USD/JPY": {"USD": 1.0, "JPY": -1.0},
    "USD/CHF": {"USD": 1.0, "CHF": -1.0},
    "AUD/USD": {"AUD": 1.0, "USD": -1.0},
    "USD/CAD": {"USD": 1.0, "CAD": -1.0},
    "NZD/USD": {"NZD": 1.0, "USD": -1.0},
}


def net_exposure(positions: List[dict]) -> Dict[str, float]:
    """Aggregate risk-weighted currency/asset exposure across open positions."""
    agg: Dict[str, float] = {}
    for p in positions:
        legs = EXPOSURE_MAP.get(p["symbol"], {})
        sign = 1.0 if p.get("direction") == "long" else -1.0
        for ccy, w in legs.items():
            agg[ccy] = agg.get(ccy, 0.0) + sign * w * p.get("risk_amount", 0.0)
    return agg


def validate_trade(*, spec: InstrumentSpec, direction: str, entry: float, stop: float,
                   rr: float, sizing: SizingResult, account: AccountState,
                   cfg: RiskConfig, data_age_seconds: float, data_quality_ok: bool,
                   current_spread_price_units: float, atr: float,
                   regime: str, minutes_to_high_impact_event: Optional[float] = None,
                   in_session: bool = True, now: Optional[datetime] = None) -> RiskDecision:
    now = now or datetime.now(timezone.utc)
    d = RiskDecision(approved=True, risk_pct_allowed=cfg.risk_per_trade_pct)

    # 1. data
    if not data_quality_ok:
        d.blocks.append("DATA_QUALITY: source failed validation — signal is not tradeable")
    if data_age_seconds is not None and data_age_seconds > cfg.max_data_age_seconds:
        d.blocks.append(f"STALE_DATA: last candle is {data_age_seconds:.0f}s old "
                        f"(limit {cfg.max_data_age_seconds}s)")

    # 2. market status / session
    if not in_session:
        d.warnings.append("SESSION: instrument outside its liquid hours — spread and slippage widen")

    # 3. spread vs edge
    if atr and atr > 0:
        ratio = current_spread_price_units / atr
        if ratio > cfg.max_spread_multiple_of_atr:
            d.blocks.append(f"SPREAD: spread is {ratio:.1%} of ATR "
                            f"(limit {cfg.max_spread_multiple_of_atr:.0%}) — costs dominate the edge")
        elif ratio > cfg.max_spread_multiple_of_atr * 0.6:
            d.warnings.append(f"SPREAD: elevated at {ratio:.1%} of ATR")

    # 4. sizing
    if not sizing.ok:
        d.blocks.append(f"SIZING: {sizing.reason}")
    else:
        if sizing.max_loss > account.equity * cfg.max_risk_per_trade_pct / 100:
            d.blocks.append("SIZING: worst-case loss exceeds per-trade ceiling")
        if sizing.margin_required > account.equity * 0.5:
            d.warnings.append("MARGIN: this position alone consumes over half of account equity as margin")

    # 5-8. loss limits
    if account.realized_pnl_today <= -account.equity * cfg.max_daily_loss_pct / 100:
        d.blocks.append(f"DAILY_LOSS: daily loss limit ({cfg.max_daily_loss_pct}%) reached — stop for today")
    if account.realized_pnl_week <= -account.equity * cfg.max_weekly_loss_pct / 100:
        d.blocks.append(f"WEEKLY_LOSS: weekly loss limit ({cfg.max_weekly_loss_pct}%) reached")
    if account.drawdown_pct >= cfg.max_drawdown_pct:
        d.blocks.append(f"DRAWDOWN: account drawdown {account.drawdown_pct:.1f}% "
                        f">= limit {cfg.max_drawdown_pct}% — review the strategy before trading again")

    # 9. portfolio exposure
    if len(account.open_positions) >= cfg.max_open_positions:
        d.blocks.append(f"MAX_POSITIONS: {cfg.max_open_positions} positions already open")
    same_asset = [p for p in account.open_positions if p["symbol"] == spec.symbol]
    if len(same_asset) >= cfg.max_positions_per_asset:
        d.blocks.append(f"DUPLICATE: already holding {spec.symbol}")
    projected_risk = account.open_risk + (sizing.risk_amount if sizing.ok else 0)
    if projected_risk > account.equity * cfg.max_portfolio_risk_pct / 100:
        d.blocks.append(f"PORTFOLIO_RISK: total open risk would reach "
                        f"{projected_risk/account.equity*100:.2f}% (limit {cfg.max_portfolio_risk_pct}%)")

    # 10. correlation
    projected = account.open_positions + [{
        "symbol": spec.symbol, "direction": direction,
        "risk_amount": sizing.risk_amount if sizing.ok else 0}]
    exposure = net_exposure(projected)
    limit = account.equity * cfg.max_correlated_exposure_pct / 100
    for ccy, amt in exposure.items():
        if abs(amt) > limit:
            d.warnings.append(f"CORRELATION: net {ccy} exposure {amt:+.2f} exceeds "
                              f"{cfg.max_correlated_exposure_pct}% of equity — these positions "
                              f"are likely to lose together")

    # 11-12. leverage / margin
    if sizing.ok and sizing.leverage_used > spec.max_leverage:
        d.blocks.append(f"LEVERAGE: effective {sizing.leverage_used:.1f}x above instrument max {spec.max_leverage}x")

    # 13. news
    if minutes_to_high_impact_event is not None:
        if 0 <= minutes_to_high_impact_event <= cfg.block_minutes_before_high_impact:
            d.blocks.append(f"EVENT: high-impact release in {minutes_to_high_impact_event:.0f} min "
                            f"— new entries blocked within {cfg.block_minutes_before_high_impact} min")
        elif -cfg.block_minutes_after_high_impact <= minutes_to_high_impact_event < 0:
            d.blocks.append(f"EVENT: high-impact release {abs(minutes_to_high_impact_event):.0f} min ago "
                            f"— post-event spreads unreliable")
        elif minutes_to_high_impact_event <= 180:
            d.warnings.append(f"EVENT: high-impact release in {minutes_to_high_impact_event:.0f} min — "
                              f"consider reduced size or waiting")

    # regime overlay
    if regime in ("unstable", "high_volatility"):
        d.warnings.append(f"REGIME: '{regime}' — risk reduced to half")
        d.risk_pct_allowed = min(d.risk_pct_allowed, cfg.risk_per_trade_pct / 2)

    # R:R
    if rr is not None and rr < cfg.min_risk_reward:
        d.blocks.append(f"RISK_REWARD: {rr:.2f} below minimum {cfg.min_risk_reward}")

    d.approved = len(d.blocks) == 0
    return d
