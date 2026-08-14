"""
Market regime engine.

Regime is a gate, not a signal. Strategies declare which regimes they are
allowed to run in; the signal engine refuses to run a strategy outside them.
"""
from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from typing import List

import pandas as pd


class Regime(str, Enum):
    STRONG_UPTREND = "strong_uptrend"
    WEAK_UPTREND = "weak_uptrend"
    STRONG_DOWNTREND = "strong_downtrend"
    WEAK_DOWNTREND = "weak_downtrend"
    RANGE = "range"
    BREAKOUT = "breakout"
    HIGH_VOLATILITY = "high_volatility"
    LOW_VOLATILITY = "low_volatility"
    UNSTABLE = "unstable"          # news-driven / erratic — trading discouraged
    UNKNOWN = "unknown"


@dataclass
class RegimeState:
    primary: Regime
    volatility: Regime
    adx: float
    atr_percentile: float
    structure: str
    notes: List[str]

    def as_dict(self) -> dict:
        return {
            "primary": self.primary.value,
            "volatility": self.volatility.value,
            "adx": None if pd.isna(self.adx) else round(float(self.adx), 2),
            "atr_percentile": None if pd.isna(self.atr_percentile) else round(float(self.atr_percentile), 3),
            "structure": self.structure,
            "notes": self.notes,
        }


def detect_regime(row: pd.Series,
                  adx_trend: float = 25.0,
                  adx_weak: float = 18.0,
                  vol_high_pct: float = 0.85,
                  vol_low_pct: float = 0.15,
                  vol_extreme_pct: float = 0.97) -> RegimeState:
    """Classify a single (already feature-enriched) bar."""
    notes: List[str] = []
    adx_v = row.get("adx", float("nan"))
    atr_p = row.get("atr_percentile", float("nan"))
    structure = row.get("structure", "mixed")
    close = row.get("close", float("nan"))
    ema_fast = row.get("ema_fast", float("nan"))
    ema_slow = row.get("ema_slow", float("nan"))
    plus_di = row.get("plus_di", float("nan"))
    minus_di = row.get("minus_di", float("nan"))
    don_hi = row.get("donchian_high", float("nan"))
    don_lo = row.get("donchian_low", float("nan"))
    bb_squeeze = row.get("bb_squeeze", float("nan"))

    if pd.isna(adx_v) or pd.isna(ema_slow) or pd.isna(atr_p):
        return RegimeState(Regime.UNKNOWN, Regime.UNKNOWN, adx_v, atr_p, str(structure),
                           ["insufficient history for regime classification"])

    # volatility regime
    if atr_p >= vol_extreme_pct:
        volatility = Regime.HIGH_VOLATILITY
        notes.append("ATR in top 3% of its own history — treat as unstable")
    elif atr_p >= vol_high_pct:
        volatility = Regime.HIGH_VOLATILITY
    elif atr_p <= vol_low_pct:
        volatility = Regime.LOW_VOLATILITY
    else:
        volatility = Regime.UNKNOWN

    bullish_stack = close > ema_fast > ema_slow
    bearish_stack = close < ema_fast < ema_slow

    if atr_p >= vol_extreme_pct and adx_v < adx_trend:
        primary = Regime.UNSTABLE
        notes.append("extreme volatility without directional strength")
    elif adx_v >= adx_trend and (bullish_stack or plus_di > minus_di) and close > ema_slow:
        primary = Regime.STRONG_UPTREND
    elif adx_v >= adx_trend and (bearish_stack or minus_di > plus_di) and close < ema_slow:
        primary = Regime.STRONG_DOWNTREND
    elif adx_v >= adx_weak and close > ema_slow:
        primary = Regime.WEAK_UPTREND
    elif adx_v >= adx_weak and close < ema_slow:
        primary = Regime.WEAK_DOWNTREND
    else:
        primary = Regime.RANGE

    # breakout overlay: quiet range that has just pushed through its own boundary
    if primary == Regime.RANGE and not pd.isna(don_hi):
        if (close > don_hi or close < don_lo) and (pd.isna(bb_squeeze) or bb_squeeze < 0.3):
            primary = Regime.BREAKOUT
            notes.append("range boundary breached after volatility compression")

    if structure == "HH_HL" and primary in (Regime.WEAK_DOWNTREND, Regime.STRONG_DOWNTREND):
        notes.append("structure (HH/HL) conflicts with trend classification — possible transition")
    if structure == "LH_LL" and primary in (Regime.WEAK_UPTREND, Regime.STRONG_UPTREND):
        notes.append("structure (LH/LL) conflicts with trend classification — possible transition")

    return RegimeState(primary, volatility, adx_v, atr_p, str(structure), notes)


TREND_REGIMES = {Regime.STRONG_UPTREND, Regime.STRONG_DOWNTREND,
                 Regime.WEAK_UPTREND, Regime.WEAK_DOWNTREND}
RANGE_REGIMES = {Regime.RANGE, Regime.LOW_VOLATILITY}
BREAKOUT_REGIMES = {Regime.BREAKOUT, Regime.STRONG_UPTREND, Regime.STRONG_DOWNTREND}
