"""
Configuration objects.

Everything that differs per broker / exchange / asset class lives here.
Nothing in the engine hard-codes contract specs, fees or risk limits.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Dict


class MarketType(str, Enum):
    CRYPTO = "crypto"
    FOREX = "forex"
    GOLD = "gold"


@dataclass(frozen=True)
class InstrumentSpec:
    """
    Broker / exchange specific contract definition.

    IMPORTANT: these values are examples. Every broker differs.
    Load real values from your broker's contract specification page
    before trusting any position size or backtest result.
    """
    symbol: str
    market: MarketType
    quote_currency: str = "USD"

    # price granularity
    tick_size: float = 0.01
    price_decimals: int = 2

    # sizing
    contract_size: float = 1.0          # units of base asset per 1.0 lot
    min_size: float = 0.01              # minimum tradable size (lots / coins)
    size_step: float = 0.01

    # forex / gold specifics
    pip_size: float = 0.0001            # 0.01 for JPY pairs, 0.01 for XAU/USD

    # costs — expressed the way each venue actually charges
    typical_spread_points: float = 0.0  # in `tick_size` units, used by backtester
    commission_per_lot: float = 0.0     # forex/gold: per lot per side, account ccy
    taker_fee_bps: float = 0.0          # crypto: basis points of notional per side
    slippage_points: float = 0.0        # modelled slippage in tick units
    swap_long_per_lot_per_day: float = 0.0
    swap_short_per_lot_per_day: float = 0.0
    funding_bps_per_8h: float = 0.0     # crypto perps only

    # margin
    max_leverage: float = 1.0

    # sessions (UTC hours the instrument is expected to be liquid)
    session_hours_utc: tuple = tuple(range(24))

    @property
    def is_crypto(self) -> bool:
        return self.market == MarketType.CRYPTO


# ---------------------------------------------------------------------------
# Example registry — REPLACE with your broker's real specs before going live.
# ---------------------------------------------------------------------------
INSTRUMENTS: Dict[str, InstrumentSpec] = {
    "BTC/USDT": InstrumentSpec(
        symbol="BTC/USDT", market=MarketType.CRYPTO, quote_currency="USDT",
        tick_size=0.1, price_decimals=1, contract_size=1.0,
        min_size=0.0001, size_step=0.0001,
        typical_spread_points=2.0, taker_fee_bps=5.0, slippage_points=2.0,
        funding_bps_per_8h=1.0, max_leverage=5.0,
    ),
    "ETH/USDT": InstrumentSpec(
        symbol="ETH/USDT", market=MarketType.CRYPTO, quote_currency="USDT",
        tick_size=0.01, price_decimals=2, contract_size=1.0,
        min_size=0.001, size_step=0.001,
        typical_spread_points=2.0, taker_fee_bps=5.0, slippage_points=2.0,
        funding_bps_per_8h=1.0, max_leverage=5.0,
    ),
    "EUR/USD": InstrumentSpec(
        symbol="EUR/USD", market=MarketType.FOREX, quote_currency="USD",
        tick_size=0.00001, price_decimals=5, pip_size=0.0001,
        contract_size=100_000, min_size=0.01, size_step=0.01,
        typical_spread_points=80, commission_per_lot=3.5, slippage_points=30,
        swap_long_per_lot_per_day=-7.0, swap_short_per_lot_per_day=2.0,
        max_leverage=30.0, session_hours_utc=tuple(range(7, 21)),
    ),
    "USD/JPY": InstrumentSpec(
        symbol="USD/JPY", market=MarketType.FOREX, quote_currency="JPY",
        tick_size=0.001, price_decimals=3, pip_size=0.01,
        contract_size=100_000, min_size=0.01, size_step=0.01,
        typical_spread_points=90, commission_per_lot=3.5, slippage_points=30,
        max_leverage=30.0, session_hours_utc=tuple(range(0, 21)),
    ),
    "XAU/USD": InstrumentSpec(
        symbol="XAU/USD", market=MarketType.GOLD, quote_currency="USD",
        tick_size=0.01, price_decimals=2, pip_size=0.01,
        contract_size=100,               # 100 oz per standard lot
        min_size=0.01, size_step=0.01,
        typical_spread_points=25, commission_per_lot=0.0, slippage_points=15,
        swap_long_per_lot_per_day=-12.0, swap_short_per_lot_per_day=4.0,
        max_leverage=20.0, session_hours_utc=tuple(range(1, 22)),
    ),
}


@dataclass
class RiskConfig:
    """Centralised, hard risk limits. The engine can only tighten these, never loosen."""
    account_equity: float = 10_000.0
    account_currency: str = "USD"

    risk_per_trade_pct: float = 1.0
    max_risk_per_trade_pct: float = 2.0        # absolute ceiling
    max_daily_loss_pct: float = 3.0
    max_weekly_loss_pct: float = 6.0
    max_drawdown_pct: float = 15.0

    max_open_positions: int = 5
    max_positions_per_asset: int = 1
    max_portfolio_risk_pct: float = 5.0        # sum of open risk
    max_correlated_exposure_pct: float = 3.0   # e.g. total USD-side risk

    min_risk_reward: float = 1.5
    max_spread_multiple_of_atr: float = 0.25   # refuse if spread eats the edge
    max_data_age_seconds: int = 300

    block_minutes_before_high_impact: int = 30
    block_minutes_after_high_impact: int = 30

    # position sizing never scales up after wins — explicitly disabled
    allow_martingale: bool = False


@dataclass
class StrategyConfig:
    """Per-strategy, per-timeframe parameters. Versioned and stored with every backtest."""
    strategy_id: str = "trend_following"
    version: str = "0.1.0"

    ema_fast: int = 50
    ema_slow: int = 200
    ema_entry: int = 20
    rsi_period: int = 14
    rsi_buy_min: float = 50.0
    rsi_buy_max: float = 75.0
    rsi_sell_min: float = 25.0
    rsi_sell_max: float = 50.0
    adx_period: int = 14
    adx_min: float = 20.0
    atr_period: int = 14
    atr_stop_multiple: float = 2.0
    tp1_r: float = 2.0
    tp2_r: float = 3.0
    # A position that has neither hit its stop nor its target after this many
    # bars has lost its premise. Without a time stop, capital can sit dead in a
    # drifting market for years and the backtest silently reports "0 trades".
    max_bars_in_trade: int = 200

    bb_period: int = 20
    bb_std: float = 2.0
    breakout_lookback: int = 20
    structure_lookback: int = 10

    # score thresholds — "setup alignment", NOT probability of profit
    strong_score: int = 75
    entry_score: int = 55

    params: Dict[str, float] = field(default_factory=dict)
