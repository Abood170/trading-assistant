"""
Strategy interface.

A strategy never returns "BUY". It returns *evidence for* and *evidence against*
a direction, plus the structural levels it would use. Scoring, risk approval and
final wording happen downstream, so every strategy is comparable and auditable.
"""
from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import List, Optional, Set

import pandas as pd

from ..config.settings import StrategyConfig
from ..regime.detector import Regime, RegimeState


@dataclass
class Evidence:
    category: str        # trend | momentum | structure | volatility | macro | sentiment | risk
    detail: str
    weight: int          # positive = supports the direction, always stated as magnitude
    value: Optional[float] = None


@dataclass
class StrategyProposal:
    strategy_id: str
    version: str
    direction: Optional[str]              # "long" | "short" | None
    entry_ref: float                      # reference price (last close)
    stop: Optional[float] = None
    invalidation: str = ""
    supporting: List[Evidence] = field(default_factory=list)
    contradicting: List[Evidence] = field(default_factory=list)
    blocked_reason: Optional[str] = None

    @property
    def raw_score(self) -> int:
        pos = sum(e.weight for e in self.supporting)
        neg = sum(e.weight for e in self.contradicting)
        return int(max(0, min(100, pos - neg)))


class Strategy(ABC):
    strategy_id: str = "base"
    version: str = "0.0.0"
    allowed_regimes: Set[Regime] = set()

    def __init__(self, cfg: StrategyConfig):
        self.cfg = cfg

    def regime_allows(self, regime: RegimeState) -> bool:
        return regime.primary in self.allowed_regimes

    @abstractmethod
    def evaluate(self, row: pd.Series, regime: RegimeState,
                 htf: Optional[pd.Series] = None) -> StrategyProposal:
        """Evaluate the latest closed bar. `htf` is the aligned higher-timeframe bar."""
        raise NotImplementedError
