"""
Reference provider implementations.

`SyntheticProvider` exists so the whole pipeline is runnable and testable with
zero API keys and zero network. It is a REGIME GENERATOR, not a market — never
report a result produced from it as a strategy result.

`CsvProvider` is the one you point at real vendor exports.
A live `CcxtCryptoProvider` sketch is included; it is the only place a vendor
SDK is allowed to be imported.
"""
from __future__ import annotations

from datetime import datetime, timedelta, timezone
from typing import Optional

import numpy as np
import pandas as pd

from .base import DataEnvelope, timeframe_to_minutes
from .quality import validate_ohlcv


class SyntheticProvider:
    """Generates OHLCV with alternating trending / ranging / volatile regimes."""
    name = "synthetic"

    def __init__(self, seed: int = 42, start_price: float = 2000.0,
                 vol: float = 0.004, market: str = "gold"):
        self.seed = seed
        self.start_price = start_price
        self.vol = vol
        self.market = market

    def fetch_ohlcv(self, symbol: str, timeframe: str, limit: int = 5000,
                    since: Optional[datetime] = None) -> DataEnvelope:
        rng = np.random.default_rng(self.seed)
        minutes = timeframe_to_minutes(timeframe)
        end = datetime.now(timezone.utc).replace(second=0, microsecond=0)
        idx = pd.date_range(end=end, periods=limit, freq=f"{minutes}min", tz="UTC")

        # regime blocks: drift and volatility change every 200-600 bars
        drifts, vols, i = [], [], 0
        while i < limit:
            block = int(rng.integers(200, 600))
            mode = rng.choice(["trend_up", "trend_down", "range", "volatile"],
                              p=[0.3, 0.25, 0.35, 0.10])
            d = {"trend_up": 0.00035, "trend_down": -0.00030, "range": 0.0, "volatile": 0.0}[mode]
            v = self.vol * {"trend_up": 1.0, "trend_down": 1.1, "range": 0.7, "volatile": 2.4}[mode]
            drifts += [d] * block
            vols += [v] * block
            i += block
        drifts, vols = np.array(drifts[:limit]), np.array(vols[:limit])

        shocks = rng.normal(0, 1, limit) * vols + drifts
        # occasional news-style gaps
        jump_idx = rng.choice(limit, size=max(1, limit // 800), replace=False)
        shocks[jump_idx] += rng.normal(0, 1, len(jump_idx)) * self.vol * 12

        close = self.start_price * np.exp(np.cumsum(shocks))
        open_ = np.concatenate([[self.start_price], close[:-1]])
        wick = np.abs(rng.normal(0, 1, limit)) * vols * close * 0.8
        high = np.maximum(open_, close) + wick
        low = np.minimum(open_, close) - wick
        volume = np.abs(rng.normal(1000, 300, limit)) * (1 + np.abs(shocks) / self.vol / 5)

        df = pd.DataFrame({"open": open_, "high": high, "low": low,
                           "close": close, "volume": volume}, index=idx)
        df.index.name = "ts"
        rep = validate_ohlcv(df, symbol, timeframe, self.name)
        return DataEnvelope(frame=df, source=self.name, symbol=symbol, market=self.market,
                            timeframe=timeframe, fetched_at=datetime.now(timezone.utc),
                            quality_ok=rep.ok, quality_issues=[i.code for i in rep.issues])


class CsvProvider:
    """Load vendor CSV exports. Expected columns: ts,open,high,low,close,volume (ts in UTC)."""
    name = "csv"

    def __init__(self, path_template: str, market: str = "forex"):
        self.path_template = path_template     # e.g. "data/{symbol}_{timeframe}.csv"
        self.market = market

    def fetch_ohlcv(self, symbol: str, timeframe: str, limit: int = 5000,
                    since: Optional[datetime] = None) -> DataEnvelope:
        path = self.path_template.format(symbol=symbol.replace("/", ""), timeframe=timeframe)
        df = pd.read_csv(path, parse_dates=["ts"]).set_index("ts").sort_index()
        if df.index.tz is None:
            df.index = df.index.tz_localize("UTC")
        if since is not None:
            df = df[df.index >= since]
        df = df.tail(limit)
        rep = validate_ohlcv(df, symbol, timeframe, f"{self.name}:{path}")
        return DataEnvelope(frame=df, source=f"{self.name}:{path}", symbol=symbol,
                            market=self.market, timeframe=timeframe,
                            fetched_at=datetime.now(timezone.utc),
                            quality_ok=rep.ok, quality_issues=[i.code for i in rep.issues])


class CcxtCryptoProvider:
    """
    Live crypto provider. Requires `pip install ccxt`.
    Read-only usage — no API key needed for public OHLCV on most exchanges.
    """
    name = "ccxt"

    def __init__(self, exchange_id: str = "binance", market: str = "crypto"):
        self.exchange_id = exchange_id
        self.market = market
        self._ex = None

    def _exchange(self):
        if self._ex is None:
            import ccxt                                   # imported lazily on purpose
            self._ex = getattr(ccxt, self.exchange_id)({"enableRateLimit": True})
        return self._ex

    def fetch_ohlcv(self, symbol: str, timeframe: str, limit: int = 1000,
                    since: Optional[datetime] = None) -> DataEnvelope:
        ex = self._exchange()
        since_ms = int(since.timestamp() * 1000) if since else None
        raw = ex.fetch_ohlcv(symbol, timeframe=timeframe, since=since_ms, limit=limit)
        df = pd.DataFrame(raw, columns=["ts", "open", "high", "low", "close", "volume"])
        df["ts"] = pd.to_datetime(df["ts"], unit="ms", utc=True)
        df = df.set_index("ts").sort_index()
        # drop the still-forming candle — using it is a classic look-ahead bug
        df = df.iloc[:-1]
        rep = validate_ohlcv(df, symbol, timeframe, f"{self.name}:{self.exchange_id}")
        return DataEnvelope(frame=df, source=f"{self.name}:{self.exchange_id}", symbol=symbol,
                            market=self.market, timeframe=timeframe,
                            fetched_at=datetime.now(timezone.utc),
                            quality_ok=rep.ok, quality_issues=[i.code for i in rep.issues])

    def fetch_order_book(self, symbol: str, depth: int = 50) -> dict:
        ob = self._exchange().fetch_order_book(symbol, depth)
        bids, asks = ob.get("bids", []), ob.get("asks", [])
        bid_vol = sum(b[1] for b in bids)
        ask_vol = sum(a[1] for a in asks)
        total = bid_vol + ask_vol
        return {
            "best_bid": bids[0][0] if bids else None,
            "best_ask": asks[0][0] if asks else None,
            "spread": (asks[0][0] - bids[0][0]) if bids and asks else None,
            "bid_volume": bid_vol, "ask_volume": ask_vol,
            "imbalance": (bid_vol - ask_vol) / total if total else None,
            "note": "order-book imbalance is descriptive, not predictive — it can be spoofed",
        }
