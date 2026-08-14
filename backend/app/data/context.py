"""
Market context: economic calendar, news, sentiment.

Design rule enforced here: context can *reduce* conviction or *block* a trade,
but a single headline can never create one. News and sentiment enter the score
with a small capped weight; the calendar enters the risk engine as a hard gate.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone
from typing import Dict, List, Optional

IMPACT_HIGH, IMPACT_MEDIUM, IMPACT_LOW = "high", "medium", "low"

# Which currencies/events each asset actually reacts to.
ASSET_SENSITIVITY: Dict[str, List[str]] = {
    "XAU/USD": ["USD"],
    "BTC/USDT": ["USD"],
    "ETH/USDT": ["USD"],
    "EUR/USD": ["USD", "EUR"],
    "GBP/USD": ["USD", "GBP"],
    "USD/JPY": ["USD", "JPY"],
    "USD/CHF": ["USD", "CHF"],
    "AUD/USD": ["USD", "AUD"],
    "USD/CAD": ["USD", "CAD"],
    "NZD/USD": ["USD", "NZD"],
}

HIGH_IMPACT_KEYWORDS = ("CPI", "NFP", "NON-FARM", "FOMC", "INTEREST RATE", "RATE DECISION",
                        "GDP", "PPI", "UNEMPLOYMENT", "ECB", "BOE", "BOJ", "POWELL")


@dataclass
class EconomicEvent:
    ts: datetime
    currency: str
    title: str
    impact: str = IMPACT_MEDIUM
    forecast: Optional[str] = None
    previous: Optional[str] = None
    actual: Optional[str] = None


@dataclass
class NewsItem:
    ts: datetime
    headline: str
    source: str
    sentiment: float = 0.0      # -1..+1
    impact: str = IMPACT_LOW
    symbols: List[str] = field(default_factory=list)


@dataclass
class MacroContext:
    symbol: str
    as_of: datetime
    next_high_impact: Optional[EconomicEvent] = None
    minutes_to_high_impact: Optional[float] = None
    upcoming: List[EconomicEvent] = field(default_factory=list)
    news_sentiment: Optional[float] = None
    news_count: int = 0
    warnings: List[str] = field(default_factory=list)

    def as_dict(self) -> dict:
        return {
            "next_high_impact": (None if not self.next_high_impact else {
                "title": self.next_high_impact.title,
                "currency": self.next_high_impact.currency,
                "ts": self.next_high_impact.ts.isoformat(),
            }),
            "minutes_to_high_impact": (None if self.minutes_to_high_impact is None
                                       else round(self.minutes_to_high_impact, 1)),
            "news_sentiment": None if self.news_sentiment is None else round(self.news_sentiment, 3),
            "news_count": self.news_count,
            "upcoming": [f"{e.ts:%Y-%m-%d %H:%M}Z {e.currency} {e.title} [{e.impact}]"
                         for e in self.upcoming[:5]],
        }


class StaticCalendarProvider:
    """In-memory calendar. Swap for a real feed by implementing `fetch_events`."""

    def __init__(self, events: List[EconomicEvent]):
        self.events = sorted(events, key=lambda e: e.ts)

    def fetch_events(self, start: datetime, end: datetime,
                     currencies: Optional[List[str]] = None) -> List[EconomicEvent]:
        out = [e for e in self.events if start <= e.ts <= end]
        if currencies:
            out = [e for e in out if e.currency in currencies]
        return out


class StaticNewsProvider:
    def __init__(self, items: List[NewsItem]):
        self.items = sorted(items, key=lambda n: n.ts)

    def fetch_news(self, since: datetime, symbols: Optional[List[str]] = None) -> List[NewsItem]:
        out = [n for n in self.items if n.ts >= since]
        if symbols:
            out = [n for n in out if not n.symbols or set(n.symbols) & set(symbols)]
        return out


def is_high_impact(event: EconomicEvent) -> bool:
    if event.impact == IMPACT_HIGH:
        return True
    return any(k in event.title.upper() for k in HIGH_IMPACT_KEYWORDS)


def build_macro_context(symbol: str, now: datetime,
                        calendar: Optional[StaticCalendarProvider] = None,
                        news: Optional[StaticNewsProvider] = None,
                        lookahead_hours: int = 24,
                        news_lookback_hours: int = 12) -> MacroContext:
    ctx = MacroContext(symbol=symbol, as_of=now)
    currencies = ASSET_SENSITIVITY.get(symbol, ["USD"])

    if calendar is not None:
        window = calendar.fetch_events(now - timedelta(minutes=60),
                                       now + timedelta(hours=lookahead_hours), currencies)
        ctx.upcoming = [e for e in window if e.ts >= now]
        highs = [e for e in window if is_high_impact(e)]
        future_highs = [e for e in highs if e.ts >= now]
        recent_highs = [e for e in highs if e.ts < now]
        if future_highs:
            nxt = future_highs[0]
            ctx.next_high_impact = nxt
            ctx.minutes_to_high_impact = (nxt.ts - now).total_seconds() / 60
            ctx.warnings.append(
                f"High-impact {nxt.currency} event '{nxt.title}' in "
                f"{ctx.minutes_to_high_impact:.0f} minutes — technical setups are frequently "
                f"invalidated across such releases")
        elif recent_highs:
            last = recent_highs[-1]
            mins = (last.ts - now).total_seconds() / 60      # negative
            ctx.next_high_impact = last
            ctx.minutes_to_high_impact = mins
            ctx.warnings.append(f"'{last.title}' released {abs(mins):.0f} minutes ago — "
                                f"spreads and volatility may still be distorted")

    if news is not None:
        items = news.fetch_news(now - timedelta(hours=news_lookback_hours), [symbol])
        ctx.news_count = len(items)
        if items:
            weights = {IMPACT_HIGH: 3.0, IMPACT_MEDIUM: 2.0, IMPACT_LOW: 1.0}
            total_w = sum(weights[i.impact] for i in items)
            ctx.news_sentiment = sum(i.sentiment * weights[i.impact] for i in items) / total_w
            strong = [i for i in items if i.impact == IMPACT_HIGH]
            for i in strong[:3]:
                ctx.warnings.append(f"High-impact headline ({i.source}): {i.headline}")
    return ctx
