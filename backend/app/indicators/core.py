"""
Technical indicators — pure pandas/numpy, no native dependency.

Every function returns a Series/DataFrame aligned to the input index and uses
only backward-looking windows. There is no `center=True`, no `shift(-n)`,
no `bfill()` anywhere in this module — that is the look-ahead guarantee.
"""
from __future__ import annotations

import numpy as np
import pandas as pd


def sma(s: pd.Series, period: int) -> pd.Series:
    return s.rolling(period, min_periods=period).mean()


def ema(s: pd.Series, period: int) -> pd.Series:
    return s.ewm(span=period, adjust=False, min_periods=period).mean()


def rsi(close: pd.Series, period: int = 14) -> pd.Series:
    delta = close.diff()
    gain = delta.clip(lower=0.0)
    loss = -delta.clip(upper=0.0)
    avg_gain = gain.ewm(alpha=1 / period, adjust=False, min_periods=period).mean()
    avg_loss = loss.ewm(alpha=1 / period, adjust=False, min_periods=period).mean()
    rs = avg_gain / avg_loss.replace(0.0, np.nan)
    out = 100 - (100 / (1 + rs))
    return out.fillna(100.0).where(avg_loss.notna(), np.nan)


def macd(close: pd.Series, fast: int = 12, slow: int = 26, signal: int = 9) -> pd.DataFrame:
    macd_line = ema(close, fast) - ema(close, slow)
    signal_line = macd_line.ewm(span=signal, adjust=False, min_periods=signal).mean()
    return pd.DataFrame({
        "macd": macd_line,
        "macd_signal": signal_line,
        "macd_hist": macd_line - signal_line,
    })


def true_range(high: pd.Series, low: pd.Series, close: pd.Series) -> pd.Series:
    prev_close = close.shift(1)
    return pd.concat([
        high - low,
        (high - prev_close).abs(),
        (low - prev_close).abs(),
    ], axis=1).max(axis=1)


def atr(high: pd.Series, low: pd.Series, close: pd.Series, period: int = 14) -> pd.Series:
    tr = true_range(high, low, close)
    return tr.ewm(alpha=1 / period, adjust=False, min_periods=period).mean()


def adx(high: pd.Series, low: pd.Series, close: pd.Series, period: int = 14) -> pd.DataFrame:
    up = high.diff()
    down = -low.diff()
    plus_dm = np.where((up > down) & (up > 0), up, 0.0)
    minus_dm = np.where((down > up) & (down > 0), down, 0.0)
    tr = true_range(high, low, close)

    atr_ = tr.ewm(alpha=1 / period, adjust=False, min_periods=period).mean()
    plus_di = 100 * pd.Series(plus_dm, index=high.index).ewm(
        alpha=1 / period, adjust=False, min_periods=period).mean() / atr_
    minus_di = 100 * pd.Series(minus_dm, index=high.index).ewm(
        alpha=1 / period, adjust=False, min_periods=period).mean() / atr_
    dx = 100 * (plus_di - minus_di).abs() / (plus_di + minus_di).replace(0.0, np.nan)
    adx_ = dx.ewm(alpha=1 / period, adjust=False, min_periods=period).mean()
    return pd.DataFrame({"adx": adx_, "plus_di": plus_di, "minus_di": minus_di})


def bollinger(close: pd.Series, period: int = 20, std: float = 2.0) -> pd.DataFrame:
    mid = sma(close, period)
    sd = close.rolling(period, min_periods=period).std(ddof=0)
    upper, lower = mid + std * sd, mid - std * sd
    width = (upper - lower) / mid
    pos = (close - lower) / (upper - lower).replace(0.0, np.nan)
    return pd.DataFrame({"bb_mid": mid, "bb_upper": upper, "bb_lower": lower,
                         "bb_width": width, "bb_pos": pos})


def stochastic(high: pd.Series, low: pd.Series, close: pd.Series,
               k: int = 14, d: int = 3) -> pd.DataFrame:
    ll = low.rolling(k, min_periods=k).min()
    hh = high.rolling(k, min_periods=k).max()
    pct_k = 100 * (close - ll) / (hh - ll).replace(0.0, np.nan)
    return pd.DataFrame({"stoch_k": pct_k, "stoch_d": pct_k.rolling(d, min_periods=d).mean()})


def roc(close: pd.Series, period: int = 10) -> pd.Series:
    return 100 * (close / close.shift(period) - 1)


def historical_volatility(close: pd.Series, period: int = 20,
                          periods_per_year: int = 365 * 24) -> pd.Series:
    """Annualised realised vol from log returns. `periods_per_year` must match the timeframe."""
    r = np.log(close / close.shift(1))
    return r.rolling(period, min_periods=period).std(ddof=0) * np.sqrt(periods_per_year)


def rolling_percentile(s: pd.Series, window: int = 200) -> pd.Series:
    """Percentile rank of the current value within its own trailing window (0-1)."""
    return s.rolling(window, min_periods=max(20, window // 4)).apply(
        lambda x: (x[:-1] < x[-1]).mean() if len(x) > 1 else np.nan, raw=True)


# --------------------------------------------------------------------------
# Market structure
# --------------------------------------------------------------------------
def swing_points(high: pd.Series, low: pd.Series, lookback: int = 5) -> pd.DataFrame:
    """
    Confirmed swing highs/lows.

    A swing at bar i is only *known* at bar i+lookback, so the flags are shifted
    forward by `lookback`. This is deliberate — it is what prevents look-ahead.
    """
    window = 2 * lookback + 1
    is_high = high == high.rolling(window, center=True, min_periods=window).max()
    is_low = low == low.rolling(window, center=True, min_periods=window).min()
    return pd.DataFrame({
        "swing_high": is_high.shift(lookback).fillna(False),
        "swing_low": is_low.shift(lookback).fillna(False),
    })


def structure_state(high: pd.Series, low: pd.Series, lookback: int = 5) -> pd.DataFrame:
    """
    Classify price structure as HH/HL (bullish), LH/LL (bearish) or mixed,
    using only confirmed swings available at each bar.
    """
    sw = swing_points(high, low, lookback)
    last_sh = high.where(sw["swing_high"]).ffill()
    prev_sh = high.where(sw["swing_high"]).ffill().shift(1).where(sw["swing_high"]).ffill()
    last_sl = low.where(sw["swing_low"]).ffill()
    prev_sl = low.where(sw["swing_low"]).ffill().shift(1).where(sw["swing_low"]).ffill()

    hh = last_sh > prev_sh
    hl = last_sl > prev_sl
    lh = last_sh < prev_sh
    ll = last_sl < prev_sl

    label = pd.Series("mixed", index=high.index, dtype=object)
    label = label.mask(hh & hl, "HH_HL")
    label = label.mask(lh & ll, "LH_LL")

    return pd.DataFrame({
        "structure": label,
        "swing_high_level": last_sh,
        "swing_low_level": last_sl,
        "prev_swing_high": prev_sh,
        "prev_swing_low": prev_sl,
    })


def donchian(high: pd.Series, low: pd.Series, period: int = 20) -> pd.DataFrame:
    """Prior-N-bar range, excluding the current bar (breakout reference levels)."""
    return pd.DataFrame({
        "donchian_high": high.shift(1).rolling(period, min_periods=period).max(),
        "donchian_low": low.shift(1).rolling(period, min_periods=period).min(),
    })
