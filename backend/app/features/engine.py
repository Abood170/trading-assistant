"""
Feature engineering.

Contract:
  * every feature at bar i uses information available at the CLOSE of bar i
  * no target/label is computed here (labels live in the ML module and are
    always shifted forward explicitly)
  * FEATURE_SET_VERSION is stored with every backtest and model artifact
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from ..config.settings import StrategyConfig
from ..indicators import core as ta

FEATURE_SET_VERSION = "features-1.0.0"

PERIODS_PER_YEAR = {
    "1m": 365 * 24 * 60, "5m": 365 * 24 * 12, "15m": 365 * 24 * 4,
    "30m": 365 * 24 * 2, "1h": 365 * 24, "4h": 365 * 6, "1d": 365,
}


def compute_features(df: pd.DataFrame, cfg: StrategyConfig, timeframe: str = "1h") -> pd.DataFrame:
    """Return a copy of `df` with all engineered features attached."""
    out = df.copy()
    o, h, l, c, v = out["open"], out["high"], out["low"], out["close"], out.get("volume")

    # returns
    out["ret"] = c.pct_change()
    out["log_ret"] = np.log(c / c.shift(1))

    # trend
    out["ema_entry"] = ta.ema(c, cfg.ema_entry)
    out["ema_fast"] = ta.ema(c, cfg.ema_fast)
    out["ema_slow"] = ta.ema(c, cfg.ema_slow)
    out["ema_100"] = ta.ema(c, 100)
    out["ema_fast_slope"] = out["ema_fast"].diff(5) / out["ema_fast"]
    out["dist_ema_slow_atr"] = np.nan  # filled after ATR

    # momentum
    out["rsi"] = ta.rsi(c, cfg.rsi_period)
    out = out.join(ta.macd(c))
    out = out.join(ta.stochastic(h, l, c))
    out["roc"] = ta.roc(c, 10)

    # volatility
    out["atr"] = ta.atr(h, l, c, cfg.atr_period)
    out["atr_pct"] = out["atr"] / c
    out["atr_percentile"] = ta.rolling_percentile(out["atr_pct"], 200)
    out["hv"] = ta.historical_volatility(c, 20, PERIODS_PER_YEAR.get(timeframe, 365 * 24))
    out = out.join(ta.bollinger(c, cfg.bb_period, cfg.bb_std))
    out["bb_squeeze"] = ta.rolling_percentile(out["bb_width"], 200)

    # trend strength
    out = out.join(ta.adx(h, l, c, cfg.adx_period))

    # structure
    out = out.join(ta.structure_state(h, l, cfg.structure_lookback))
    out = out.join(ta.donchian(h, l, cfg.breakout_lookback))

    # normalised distances (comparable across assets)
    out["dist_ema_slow_atr"] = (c - out["ema_slow"]) / out["atr"]
    out["dist_ema_fast_atr"] = (c - out["ema_fast"]) / out["atr"]

    # volume / activity
    if v is not None:
        out["vol_sma"] = v.rolling(20, min_periods=20).mean()
        out["vol_ratio"] = v / out["vol_sma"].replace(0.0, np.nan)
    else:
        out["vol_ratio"] = np.nan

    # session context (UTC hour)
    out["hour_utc"] = out.index.hour
    out["dow"] = out.index.dayofweek

    out.attrs["feature_set_version"] = FEATURE_SET_VERSION
    out.attrs["strategy_version"] = f"{cfg.strategy_id}@{cfg.version}"
    return out


def assert_no_lookahead(df_features: pd.DataFrame, price_col: str = "close") -> None:
    """
    Cheap regression test: recomputing features on a truncated history must give
    identical values for the bars that both runs share.
    Used in tests/ and callable in CI.
    """
    from ..config.settings import StrategyConfig as _S
    cut = len(df_features) // 2
    full = compute_features(df_features[["open", "high", "low", "close", "volume"]], _S())
    part = compute_features(df_features[["open", "high", "low", "close", "volume"]].iloc[:cut], _S())
    cols = [c for c in part.columns if part[c].dtype.kind in "fc"]
    a = full[cols].iloc[:cut].tail(50)
    b = part[cols].tail(50)
    diff = (a - b).abs().max().max()
    if not (pd.isna(diff) or diff < 1e-8):
        raise AssertionError(f"look-ahead detected: max feature drift {diff}")
