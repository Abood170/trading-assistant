"""
Baseline rule-based strategies.

These are the reference implementations. No ML is allowed into the system until
one of these has a documented walk-forward result to beat.
"""
from __future__ import annotations

from typing import Optional

import pandas as pd

from ..regime.detector import Regime, RegimeState
from .base import Evidence, Strategy, StrategyProposal


def _htf_alignment(htf: Optional[pd.Series], direction: str) -> Optional[Evidence]:
    """Higher-timeframe agreement is evidence, never a guarantee."""
    if htf is None or pd.isna(htf.get("ema_slow", float("nan"))):
        return None
    bull = htf["close"] > htf["ema_slow"] and htf.get("ema_fast", 0) > htf["ema_slow"]
    bear = htf["close"] < htf["ema_slow"] and htf.get("ema_fast", 0) < htf["ema_slow"]
    if direction == "long" and bull:
        return Evidence("trend", "Higher timeframe is aligned bullish (price and EMA stack above EMA slow)", 15)
    if direction == "short" and bear:
        return Evidence("trend", "Higher timeframe is aligned bearish (price and EMA stack below EMA slow)", 15)
    if direction == "long" and bear:
        return Evidence("trend", "Higher timeframe is bearish — signal fights the dominant trend", 20)
    if direction == "short" and bull:
        return Evidence("trend", "Higher timeframe is bullish — signal fights the dominant trend", 20)
    return Evidence("trend", "Higher timeframe is neutral — no dominant trend to lean on", 5)


class TrendFollowing(Strategy):
    strategy_id = "trend_following"
    version = "1.0.0"
    allowed_regimes = {Regime.STRONG_UPTREND, Regime.STRONG_DOWNTREND,
                       Regime.WEAK_UPTREND, Regime.WEAK_DOWNTREND}

    def evaluate(self, row: pd.Series, regime: RegimeState,
                 htf: Optional[pd.Series] = None) -> StrategyProposal:
        cfg = self.cfg
        p = StrategyProposal(self.strategy_id, self.version, None, float(row["close"]))

        if not self.regime_allows(regime):
            p.blocked_reason = f"trend strategy disabled in regime '{regime.primary.value}'"
            return p
        if pd.isna(row.get("atr")) or pd.isna(row.get("ema_slow")) or pd.isna(row.get("adx")):
            p.blocked_reason = "insufficient history"
            return p

        close, atr_v, rsi_v, adx_v = row["close"], row["atr"], row["rsi"], row["adx"]
        bull = row["ema_fast"] > row["ema_slow"] and close > row["ema_fast"]
        bear = row["ema_fast"] < row["ema_slow"] and close < row["ema_fast"]

        if bull:
            p.direction = "long"
        elif bear:
            p.direction = "short"
        else:
            p.blocked_reason = "no EMA structure agreement"
            return p

        # --- supporting / contradicting evidence ---
        p.supporting.append(Evidence("trend",
            f"EMA{cfg.ema_fast}/EMA{cfg.ema_slow} stack agrees with direction", 20))

        if adx_v >= cfg.adx_min:
            p.supporting.append(Evidence("trend", f"ADX {adx_v:.1f} confirms trend strength", 15, adx_v))
        else:
            p.contradicting.append(Evidence("trend", f"ADX {adx_v:.1f} below threshold {cfg.adx_min}", 15, adx_v))

        if p.direction == "long":
            if cfg.rsi_buy_min <= rsi_v <= cfg.rsi_buy_max:
                p.supporting.append(Evidence("momentum", f"RSI {rsi_v:.1f} in constructive band", 15, rsi_v))
            elif rsi_v > cfg.rsi_buy_max:
                p.contradicting.append(Evidence("momentum", f"RSI {rsi_v:.1f} stretched — chasing risk", 10, rsi_v))
            else:
                p.contradicting.append(Evidence("momentum", f"RSI {rsi_v:.1f} weak for a long", 10, rsi_v))
        else:
            if cfg.rsi_sell_min <= rsi_v <= cfg.rsi_sell_max:
                p.supporting.append(Evidence("momentum", f"RSI {rsi_v:.1f} in constructive band", 15, rsi_v))
            elif rsi_v < cfg.rsi_sell_min:
                p.contradicting.append(Evidence("momentum", f"RSI {rsi_v:.1f} stretched — chasing risk", 10, rsi_v))
            else:
                p.contradicting.append(Evidence("momentum", f"RSI {rsi_v:.1f} weak for a short", 10, rsi_v))

        struct = row.get("structure", "mixed")
        if (p.direction == "long" and struct == "HH_HL") or (p.direction == "short" and struct == "LH_LL"):
            p.supporting.append(Evidence("structure", f"Price structure {struct} confirms direction", 20))
        elif struct in ("HH_HL", "LH_LL"):
            p.contradicting.append(Evidence("structure", f"Price structure {struct} opposes direction", 20))
        else:
            p.contradicting.append(Evidence("structure", "Price structure is mixed — no confirmed swing sequence", 5))

        mh = row.get("macd_hist", float("nan"))
        if not pd.isna(mh):
            if (p.direction == "long" and mh > 0) or (p.direction == "short" and mh < 0):
                p.supporting.append(Evidence("momentum", "MACD histogram agrees with direction", 10, mh))
            else:
                p.contradicting.append(Evidence("momentum", "MACD histogram disagrees with direction", 10, mh))

        atr_p = row.get("atr_percentile", float("nan"))
        if not pd.isna(atr_p):
            if 0.2 <= atr_p <= 0.85:
                p.supporting.append(Evidence("volatility", f"ATR percentile {atr_p:.2f} in workable range", 10, atr_p))
            else:
                p.contradicting.append(Evidence("volatility",
                    f"ATR percentile {atr_p:.2f} outside workable range (dead or erratic market)", 10, atr_p))

        ev = _htf_alignment(htf, p.direction)
        if ev is not None:
            (p.supporting if "aligned" in ev.detail else p.contradicting).append(ev)

        # --- structural stop ---
        dist = cfg.atr_stop_multiple * atr_v
        if p.direction == "long":
            swing = row.get("swing_low_level", float("nan"))
            p.stop = float(min(close - dist, swing - 0.25 * atr_v)) if not pd.isna(swing) else float(close - dist)
            p.invalidation = (f"Close below {p.stop:.5f} (last swing low / {cfg.atr_stop_multiple}xATR), "
                              f"or ADX falling back under {cfg.adx_min}, or EMA stack flipping bearish.")
        else:
            swing = row.get("swing_high_level", float("nan"))
            p.stop = float(max(close + dist, swing + 0.25 * atr_v)) if not pd.isna(swing) else float(close + dist)
            p.invalidation = (f"Close above {p.stop:.5f} (last swing high / {cfg.atr_stop_multiple}xATR), "
                              f"or ADX falling back under {cfg.adx_min}, or EMA stack flipping bullish.")
        return p


class Breakout(Strategy):
    strategy_id = "breakout"
    version = "1.0.0"
    allowed_regimes = {Regime.BREAKOUT, Regime.STRONG_UPTREND, Regime.STRONG_DOWNTREND, Regime.RANGE}

    def evaluate(self, row: pd.Series, regime: RegimeState,
                 htf: Optional[pd.Series] = None) -> StrategyProposal:
        cfg = self.cfg
        p = StrategyProposal(self.strategy_id, self.version, None, float(row["close"]))
        if not self.regime_allows(regime):
            p.blocked_reason = f"breakout strategy disabled in regime '{regime.primary.value}'"
            return p
        hi, lo = row.get("donchian_high"), row.get("donchian_low")
        if pd.isna(hi) or pd.isna(lo) or pd.isna(row.get("atr")):
            p.blocked_reason = "insufficient history"
            return p

        close, atr_v = row["close"], row["atr"]
        if close > hi:
            p.direction = "long"
            p.supporting.append(Evidence("structure",
                f"Close broke {cfg.breakout_lookback}-bar range high {hi:.5f}", 25))
        elif close < lo:
            p.direction = "short"
            p.supporting.append(Evidence("structure",
                f"Close broke {cfg.breakout_lookback}-bar range low {lo:.5f}", 25))
        else:
            p.blocked_reason = "price inside range — no breakout"
            return p

        squeeze = row.get("bb_squeeze", float("nan"))
        if not pd.isna(squeeze) and squeeze < 0.35:
            p.supporting.append(Evidence("volatility",
                f"Breakout followed volatility compression (BB width pct {squeeze:.2f})", 15, squeeze))
        vr = row.get("vol_ratio", float("nan"))
        if not pd.isna(vr):
            if vr >= 1.3:
                p.supporting.append(Evidence("volatility", f"Activity expansion: volume {vr:.2f}x its 20-bar average", 15, vr))
            else:
                p.contradicting.append(Evidence("volatility",
                    f"No activity expansion (volume {vr:.2f}x average) — breakouts on thin volume fail more often", 15, vr))

        adx_v = row.get("adx", float("nan"))
        if adx_v >= cfg.adx_min:
            p.supporting.append(Evidence("trend", f"ADX {adx_v:.1f} supports continuation", 10, adx_v))
        else:
            p.contradicting.append(Evidence("trend", f"ADX {adx_v:.1f} weak — elevated false-break risk", 10, adx_v))

        ev = _htf_alignment(htf, p.direction)
        if ev is not None:
            (p.supporting if "aligned" in ev.detail else p.contradicting).append(ev)

        if p.direction == "long":
            p.stop = float(min(hi - 0.5 * atr_v, close - cfg.atr_stop_multiple * atr_v))
            p.invalidation = f"Price closing back inside the range under {hi:.5f} = failed breakout."
        else:
            p.stop = float(max(lo + 0.5 * atr_v, close + cfg.atr_stop_multiple * atr_v))
            p.invalidation = f"Price closing back inside the range above {lo:.5f} = failed breakdown."
        return p


class MeanReversion(Strategy):
    strategy_id = "mean_reversion"
    version = "1.0.0"
    allowed_regimes = {Regime.RANGE, Regime.LOW_VOLATILITY}

    def evaluate(self, row: pd.Series, regime: RegimeState,
                 htf: Optional[pd.Series] = None) -> StrategyProposal:
        cfg = self.cfg
        p = StrategyProposal(self.strategy_id, self.version, None, float(row["close"]))
        if not self.regime_allows(regime):
            p.blocked_reason = (f"mean reversion disabled in regime '{regime.primary.value}' "
                                f"— never fade a confirmed trend")
            return p
        if pd.isna(row.get("bb_pos")) or pd.isna(row.get("atr")):
            p.blocked_reason = "insufficient history"
            return p

        close, atr_v, bb_pos, rsi_v = row["close"], row["atr"], row["bb_pos"], row["rsi"]
        adx_v = row.get("adx", float("nan"))
        if adx_v >= cfg.adx_min:
            p.blocked_reason = f"ADX {adx_v:.1f} indicates trend — mean reversion not permitted"
            return p

        if bb_pos <= 0.05 and rsi_v <= 32:
            p.direction = "long"
            p.supporting.append(Evidence("structure", f"Price at lower band (pos {bb_pos:.2f}) inside a confirmed range", 25, bb_pos))
            p.supporting.append(Evidence("momentum", f"RSI {rsi_v:.1f} statistically stretched", 20, rsi_v))
        elif bb_pos >= 0.95 and rsi_v >= 68:
            p.direction = "short"
            p.supporting.append(Evidence("structure", f"Price at upper band (pos {bb_pos:.2f}) inside a confirmed range", 25, bb_pos))
            p.supporting.append(Evidence("momentum", f"RSI {rsi_v:.1f} statistically stretched", 20, rsi_v))
        else:
            p.blocked_reason = "no statistically significant deviation"
            return p

        p.supporting.append(Evidence("trend", f"ADX {adx_v:.1f} confirms weak trend — range conditions", 15, adx_v))
        if regime.volatility == Regime.HIGH_VOLATILITY:
            p.contradicting.append(Evidence("volatility", "Volatility regime is high — range boundaries are unreliable", 25))

        dist = cfg.atr_stop_multiple * atr_v
        p.stop = float(close - dist) if p.direction == "long" else float(close + dist)
        p.invalidation = ("A decisive close outside the band with expanding ATR means the range is breaking — "
                          "the mean-reversion premise is void, do not average down.")
        return p


STRATEGY_REGISTRY = {
    TrendFollowing.strategy_id: TrendFollowing,
    Breakout.strategy_id: Breakout,
    MeanReversion.strategy_id: MeanReversion,
}
