"""
Data quality gate.

No signal is ever produced from data that has not passed through here.
The result is attached to the signal so the user sees data health, not just a price.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import List

import numpy as np
import pandas as pd

from .base import timeframe_to_minutes

CRITICAL = "critical"
WARNING = "warning"


@dataclass
class QualityIssue:
    level: str
    code: str
    detail: str


@dataclass
class DataQualityReport:
    symbol: str
    timeframe: str
    source: str
    checked_at: datetime
    rows: int
    last_candle_ts: pd.Timestamp | None = None
    age_seconds: float | None = None
    issues: List[QualityIssue] = field(default_factory=list)

    @property
    def has_critical(self) -> bool:
        return any(i.level == CRITICAL for i in self.issues)

    @property
    def ok(self) -> bool:
        return not self.has_critical

    def summary(self) -> str:
        if not self.issues:
            return "clean"
        return "; ".join(f"[{i.level}] {i.code}: {i.detail}" for i in self.issues)


def validate_ohlcv(df: pd.DataFrame, symbol: str, timeframe: str, source: str,
                   max_age_seconds: int = 300,
                   now: datetime | None = None) -> DataQualityReport:
    now = now or datetime.now(timezone.utc)
    rep = DataQualityReport(symbol=symbol, timeframe=timeframe, source=source,
                            checked_at=now, rows=len(df))

    if df.empty:
        rep.issues.append(QualityIssue(CRITICAL, "empty", "no candles returned"))
        return rep

    # --- index / timezone ---
    if not isinstance(df.index, pd.DatetimeIndex):
        rep.issues.append(QualityIssue(CRITICAL, "bad_index", "index is not datetime"))
        return rep
    if df.index.tz is None:
        rep.issues.append(QualityIssue(CRITICAL, "naive_tz", "timestamps are not tz-aware UTC"))
    if not df.index.is_monotonic_increasing:
        rep.issues.append(QualityIssue(CRITICAL, "unsorted", "timestamps not sorted ascending"))

    # --- duplicates ---
    dupes = int(df.index.duplicated().sum())
    if dupes:
        rep.issues.append(QualityIssue(CRITICAL, "duplicate_candles", f"{dupes} duplicated timestamps"))

    # --- OHLC integrity ---
    o, h, l, c = df["open"], df["high"], df["low"], df["close"]
    bad_hl = int((h < l).sum())
    if bad_hl:
        rep.issues.append(QualityIssue(CRITICAL, "high_lt_low", f"{bad_hl} candles with high < low"))
    bad_range = int(((o > h) | (o < l) | (c > h) | (c < l)).sum())
    if bad_range:
        rep.issues.append(QualityIssue(CRITICAL, "ohlc_out_of_range",
                                       f"{bad_range} candles with open/close outside high-low"))
    nan_rows = int(df[["open", "high", "low", "close"]].isna().any(axis=1).sum())
    if nan_rows:
        rep.issues.append(QualityIssue(CRITICAL, "nan_ohlc", f"{nan_rows} candles contain NaN"))
    nonpos = int((df[["open", "high", "low", "close"]] <= 0).any(axis=1).sum())
    if nonpos:
        rep.issues.append(QualityIssue(CRITICAL, "non_positive_price", f"{nonpos} candles <= 0"))

    # --- gaps / missing candles ---
    step = pd.Timedelta(minutes=timeframe_to_minutes(timeframe))
    deltas = df.index.to_series().diff().dropna()
    if len(deltas):
        missing = int((deltas > step * 1.5).sum())
        if missing:
            # gaps are normal for forex/gold weekends -> warning, not critical
            rep.issues.append(QualityIssue(WARNING, "gaps",
                                           f"{missing} gaps larger than one candle interval"))

    # --- stale data ---
    last_ts = df.index[-1]
    rep.last_candle_ts = last_ts
    age = (pd.Timestamp(now) - last_ts).total_seconds()
    rep.age_seconds = age
    tolerance = timeframe_to_minutes(timeframe) * 60 * 2
    if age > max(max_age_seconds, tolerance):
        rep.issues.append(QualityIssue(
            CRITICAL, "stale_data",
            f"last candle is {age/60:.1f} min old (limit {max(max_age_seconds, tolerance)/60:.1f} min)"))

    # --- abnormal returns (possible bad tick / provider glitch) ---
    rets = np.log(c / c.shift(1)).dropna()
    if len(rets) > 30:
        sigma = rets.std()
        if sigma > 0:
            spikes = int((rets.abs() > 12 * sigma).sum())
            if spikes:
                rep.issues.append(QualityIssue(WARNING, "price_spike",
                                               f"{spikes} candles beyond 12 sigma — verify against 2nd source"))

    # --- bid/ask sanity if present ---
    if {"bid", "ask"}.issubset(df.columns):
        crossed = int((df["ask"] < df["bid"]).sum())
        if crossed:
            rep.issues.append(QualityIssue(CRITICAL, "crossed_quote", f"{crossed} rows with ask < bid"))

    return rep
