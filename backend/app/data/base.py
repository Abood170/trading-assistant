"""
Provider abstractions.

The engine never imports ccxt / MT5 / a vendor SDK directly. It talks to these
Protocols only, so a provider can be swapped or mocked in tests.

Canonical candle frame (always UTC, always sorted, always closed candles):
    index: DatetimeIndex (tz-aware, UTC)
    columns: open, high, low, close, volume, [bid, ask, spread]
"""
from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime
from typing import List, Optional, Protocol, runtime_checkable

import pandas as pd

OHLCV_COLUMNS = ["open", "high", "low", "close", "volume"]


@dataclass
class DataEnvelope:
    """Every dataset carries its provenance. Nothing anonymous reaches the engine."""
    frame: pd.DataFrame
    source: str
    symbol: str
    market: str
    timeframe: str
    fetched_at: datetime
    quality_ok: bool = True
    quality_issues: List[str] = None

    def __post_init__(self):
        if self.quality_issues is None:
            self.quality_issues = []


@runtime_checkable
class MarketDataProvider(Protocol):
    name: str

    def fetch_ohlcv(self, symbol: str, timeframe: str, limit: int = 1000,
                    since: Optional[datetime] = None) -> DataEnvelope: ...


@runtime_checkable
class CryptoDataProvider(MarketDataProvider, Protocol):
    def fetch_order_book(self, symbol: str, depth: int = 50) -> dict: ...
    def fetch_funding_rate(self, symbol: str) -> Optional[float]: ...
    def fetch_open_interest(self, symbol: str) -> Optional[float]: ...


@runtime_checkable
class ForexDataProvider(MarketDataProvider, Protocol):
    def fetch_quote(self, symbol: str) -> dict: ...   # {'bid':..,'ask':..,'ts':..}


@runtime_checkable
class GoldDataProvider(MarketDataProvider, Protocol):
    def fetch_quote(self, symbol: str) -> dict: ...


@runtime_checkable
class NewsDataProvider(Protocol):
    def fetch_news(self, since: datetime, symbols: Optional[List[str]] = None) -> List[dict]: ...


@runtime_checkable
class EconomicCalendarProvider(Protocol):
    def fetch_events(self, start: datetime, end: datetime,
                     currencies: Optional[List[str]] = None) -> List[dict]: ...


@runtime_checkable
class OnChainDataProvider(Protocol):
    def fetch_metric(self, asset: str, metric: str, since: datetime) -> pd.Series: ...


TIMEFRAME_MINUTES = {
    "1m": 1, "5m": 5, "15m": 15, "30m": 30,
    "1h": 60, "4h": 240, "1d": 1440,
}


def timeframe_to_minutes(tf: str) -> int:
    tf = tf.lower()
    if tf not in TIMEFRAME_MINUTES:
        raise ValueError(f"Unsupported timeframe: {tf}")
    return TIMEFRAME_MINUTES[tf]


def resample(df: pd.DataFrame, target_tf: str) -> pd.DataFrame:
    """Resample a lower timeframe frame into a higher one (closed candles only)."""
    minutes = timeframe_to_minutes(target_tf)
    rule = f"{minutes}min"
    out = df.resample(rule, label="right", closed="right").agg({
        "open": "first", "high": "max", "low": "min",
        "close": "last", "volume": "sum",
    })
    return out.dropna(subset=["open", "high", "low", "close"])
