"""
Signal schema.

The wording is deliberate: every state is a *candidate*, never an instruction.
A Signal that cannot state its evidence, its contradictions, its data age and
its invalidation condition is considered invalid and is not emitted.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, field
from datetime import datetime
from enum import Enum
from typing import Any, Dict, List, Optional


class SignalState(str, Enum):
    STRONG_BUY_CANDIDATE = "STRONG_BUY_CANDIDATE"
    BUY_CANDIDATE = "BUY_CANDIDATE"
    HOLD = "HOLD"
    SELL_CANDIDATE = "SELL_CANDIDATE"
    STRONG_SELL_CANDIDATE = "STRONG_SELL_CANDIDATE"
    NO_TRADE = "NO_TRADE"
    HIGH_RISK = "HIGH_RISK"


DISCLAIMER = (
    "This is a decision-support output, not financial advice and not a prediction. "
    "The score measures how many independent conditions currently align — it is NOT a "
    "probability of profit. Historical and backtested performance does not guarantee "
    "future results. Any position can lose money."
)


@dataclass
class Signal:
    # identity
    symbol: str
    market: str
    timeframe: str
    strategy_id: str
    strategy_version: str
    generated_at: datetime

    # state
    state: SignalState
    direction: Optional[str] = None            # long | short | None
    score: int = 0                             # setup alignment 0-100

    # levels
    entry_low: Optional[float] = None
    entry_high: Optional[float] = None
    stop: Optional[float] = None
    tp1: Optional[float] = None
    tp2: Optional[float] = None
    risk_reward_tp1: Optional[float] = None
    risk_reward_tp2: Optional[float] = None

    # sizing (filled by the risk engine)
    position_size: Optional[float] = None
    size_unit: str = ""
    notional: Optional[float] = None
    risk_amount: Optional[float] = None
    risk_pct: Optional[float] = None
    max_loss_at_stop: Optional[float] = None
    leverage_used: Optional[float] = None
    estimated_costs: Optional[float] = None

    # explanation
    supporting: List[Dict[str, Any]] = field(default_factory=list)
    contradicting: List[Dict[str, Any]] = field(default_factory=list)
    score_breakdown: Dict[str, int] = field(default_factory=dict)
    regime: Dict[str, Any] = field(default_factory=dict)
    mtf_alignment: Dict[str, Any] = field(default_factory=dict)
    macro_context: Dict[str, Any] = field(default_factory=dict)
    news_warnings: List[str] = field(default_factory=list)
    risk_blocks: List[str] = field(default_factory=list)
    invalidation: str = ""

    # provenance
    data_source: str = ""
    data_timestamp: Optional[datetime] = None
    data_age_seconds: Optional[float] = None
    data_quality: str = "unknown"

    disclaimer: str = DISCLAIMER

    def to_dict(self) -> dict:
        d = asdict(self)
        d["state"] = self.state.value
        for k in ("generated_at", "data_timestamp"):
            if d.get(k) is not None:
                d[k] = d[k].isoformat()
        return d

    def to_text(self) -> str:
        """Human-readable report — the format the dashboard mirrors."""
        L = []
        A = L.append
        A(f"{self.symbol}  [{self.market}]  {self.timeframe}   strategy={self.strategy_id}@{self.strategy_version}")
        A(f"STATE: {self.state.value}   setup alignment score: {self.score}/100")
        A("")
        A("MARKET STATUS")
        A(f"  regime      : {self.regime.get('primary')}  (ADX {self.regime.get('adx')}, "
          f"ATR pct {self.regime.get('atr_percentile')})")
        A(f"  volatility  : {self.regime.get('volatility')}")
        A(f"  structure   : {self.regime.get('structure')}")
        if self.mtf_alignment:
            A(f"  MTF         : {self.mtf_alignment}")
        if self.state in (SignalState.NO_TRADE, SignalState.HIGH_RISK, SignalState.HOLD):
            A("")
        else:
            A("")
            A("SETUP")
            A(f"  direction   : {self.direction}")
            A(f"  entry zone  : {self.entry_low} - {self.entry_high}")
            A(f"  stop        : {self.stop}")
            A(f"  target 1    : {self.tp1}  (R:R {self.risk_reward_tp1})")
            A(f"  target 2    : {self.tp2}  (R:R {self.risk_reward_tp2})")
            A("")
            A("RISK")
            A(f"  size        : {self.position_size} {self.size_unit}")
            A(f"  notional    : {self.notional}")
            A(f"  risk        : {self.risk_amount} ({self.risk_pct}% of equity)")
            A(f"  max loss @ stop (incl. costs): {self.max_loss_at_stop}")
            if self.leverage_used:
                A(f"  leverage    : {self.leverage_used}x")
        A("")
        A("SUPPORTING EVIDENCE")
        for e in self.supporting:
            A(f"  + [{e['category']}] {e['detail']}  (+{e['weight']})")
        A("CONTRADICTING EVIDENCE")
        if not self.contradicting:
            A("  (none detected — absence of contradiction is not confirmation)")
        for e in self.contradicting:
            A(f"  - [{e['category']}] {e['detail']}  (-{e['weight']})")
        if self.news_warnings:
            A("")
            A("WARNINGS")
            for w in self.news_warnings:
                A(f"  ! {w}")
        if self.risk_blocks:
            A("")
            A("RISK ENGINE BLOCKS")
            for b in self.risk_blocks:
                A(f"  x {b}")
        if self.invalidation:
            A("")
            A("INVALIDATION")
            A(f"  {self.invalidation}")
        A("")
        A("DATA")
        A(f"  source={self.data_source}  last candle={self.data_timestamp}  "
          f"age={self.data_age_seconds}s  quality={self.data_quality}")
        A("")
        A(self.disclaimer)
        return "\n".join(L)
