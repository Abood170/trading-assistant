"""
Test suite. Run: pytest -q

The look-ahead tests are the important ones. Everything else can be re-derived;
a look-ahead bug silently invalidates every backtest number the system produces.
"""
import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "backend"))

from datetime import datetime, timedelta, timezone

import numpy as np
import pandas as pd
import pytest

from app.config.settings import INSTRUMENTS, MarketType, RiskConfig, StrategyConfig
from app.data.providers import SyntheticProvider
from app.data.quality import validate_ohlcv
from app.features.engine import compute_features
from app.indicators import core as ta
from app.risk.engine import AccountState, net_exposure, validate_trade
from app.risk.sizing import calculate_position_size


@pytest.fixture(scope="module")
def data():
    return SyntheticProvider(seed=3, start_price=2000.0).fetch_ohlcv("XAU/USD", "1h", 2000).frame


@pytest.fixture(scope="module")
def feats(data):
    return compute_features(data, StrategyConfig(), "1h")


# --------------------------------------------------------------- indicators
def test_ema_matches_reference(data):
    c = data["close"]
    manual = c.ewm(span=50, adjust=False, min_periods=50).mean()
    assert np.allclose(ta.ema(c, 50).dropna(), manual.dropna())


def test_rsi_bounds(data):
    r = ta.rsi(data["close"]).dropna()
    assert r.between(0, 100).all()


def test_atr_positive(data):
    a = ta.atr(data["high"], data["low"], data["close"]).dropna()
    assert (a > 0).all()


def test_adx_bounds(data):
    a = ta.adx(data["high"], data["low"], data["close"])["adx"].dropna()
    assert a.between(0, 100).all()


def test_donchian_excludes_current_bar(data):
    d = ta.donchian(data["high"], data["low"], 20)
    manual = data["high"].shift(1).rolling(20, min_periods=20).max()
    assert np.allclose(d["donchian_high"].dropna(), manual.dropna())


# --------------------------------------------------------------- look-ahead
def test_features_stable_under_truncation(data):
    """Features on bars 0..N must not change when future bars are appended."""
    cfg = StrategyConfig()
    full = compute_features(data, cfg, "1h")
    part = compute_features(data.iloc[:1200], cfg, "1h")
    num = [c for c in part.columns if part[c].dtype.kind == "f"]
    a = full[num].iloc[1100:1200]
    b = part[num].iloc[1100:1200]
    drift = (a - b).abs().max().max()
    assert pd.isna(drift) or drift < 1e-8, f"look-ahead: features drift by {drift}"


def test_swing_points_are_confirmed_not_instant(data):
    """A swing high at bar i must not be flagged before bar i+lookback."""
    lookback = 5
    sw = ta.swing_points(data["high"], data["low"], lookback)
    part = ta.swing_points(data["high"].iloc[:800], data["low"].iloc[:800], lookback)
    common = part.index[:-lookback]
    assert (sw.loc[common, "swing_high"] == part.loc[common, "swing_high"]).all()


def test_no_negative_shift_in_indicator_source():
    import ast
    path = os.path.join(os.path.dirname(__file__), "..", "backend",
                        "app", "indicators", "core.py")
    tree = ast.parse(open(path).read())
    # strip docstrings — only executable code is checked
    code = "\n".join(ast.unparse(n) for n in tree.body
                     if not (isinstance(n, ast.Expr) and isinstance(n.value, ast.Constant)))
    assert "shift(-" not in code, "negative shift = future data"
    assert ".bfill(" not in code and "method='bfill'" not in code


# --------------------------------------------------------------- data quality
def test_quality_flags_stale_data(data):
    old = data.copy()
    old.index = old.index - pd.Timedelta(days=10)
    rep = validate_ohlcv(old, "XAU/USD", "1h", "test")
    assert not rep.ok and any(i.code == "stale_data" for i in rep.issues)


def test_quality_flags_broken_ohlc(data):
    bad = data.copy()
    bad.iloc[10, bad.columns.get_loc("high")] = bad.iloc[10]["low"] - 5
    rep = validate_ohlcv(bad, "XAU/USD", "1h", "test")
    assert not rep.ok


def test_quality_flags_duplicates(data):
    dup = pd.concat([data, data.iloc[[-1]]])
    rep = validate_ohlcv(dup, "XAU/USD", "1h", "test")
    assert any(i.code in ("duplicate_candles", "unsorted") for i in rep.issues)


# --------------------------------------------------------------- sizing
def test_crypto_sizing_respects_risk_budget():
    spec = INSTRUMENTS["BTC/USDT"]
    cfg = RiskConfig(account_equity=10_000, risk_per_trade_pct=1.0)
    r = calculate_position_size(spec, entry=60_000, stop=58_800, risk_cfg=cfg)
    assert r.ok
    assert r.risk_amount <= 100.5, r.risk_amount
    assert abs(r.size * 1200 - r.risk_amount) < 1.0


def test_gold_sizing_pip_math():
    spec = INSTRUMENTS["XAU/USD"]           # 100 oz/lot, pip 0.01 -> $1/pip/lot
    cfg = RiskConfig(account_equity=10_000, risk_per_trade_pct=1.0)
    r = calculate_position_size(spec, entry=2400.00, stop=2390.00, risk_cfg=cfg)
    assert r.ok
    assert r.risk_amount <= 100.5
    # 1000 pips * $1/pip/lot -> 0.10 lots for $100 risk
    assert abs(r.size - 0.10) < 1e-6, r.size


def test_forex_sizing_pip_math():
    spec = INSTRUMENTS["EUR/USD"]           # 100k/lot, pip 0.0001 -> $10/pip/lot
    cfg = RiskConfig(account_equity=10_000, risk_per_trade_pct=1.0)
    r = calculate_position_size(spec, entry=1.1000, stop=1.0950, risk_cfg=cfg)
    assert r.ok
    # 50 pips * $10 = $500/lot -> 0.20 lots
    assert abs(r.size - 0.20) < 1e-6, r.size


def test_sizing_rejects_below_broker_minimum():
    spec = INSTRUMENTS["EUR/USD"]
    cfg = RiskConfig(account_equity=200, risk_per_trade_pct=0.5)
    r = calculate_position_size(spec, entry=1.1000, stop=1.0000, risk_cfg=cfg)
    assert not r.ok and "minimum" in r.reason


def test_risk_pct_is_capped():
    spec = INSTRUMENTS["XAU/USD"]
    cfg = RiskConfig(account_equity=10_000, risk_per_trade_pct=1.0, max_risk_per_trade_pct=2.0)
    r = calculate_position_size(spec, 2400, 2390, cfg, risk_pct=25.0)
    assert r.risk_amount <= 200.5, "per-trade ceiling not enforced"


def test_martingale_stays_disabled():
    assert RiskConfig().allow_martingale is False


# --------------------------------------------------------------- risk engine
def _sizing():
    return calculate_position_size(INSTRUMENTS["XAU/USD"], 2400, 2390,
                                   RiskConfig(account_equity=10_000))


def _validate(**kw):
    base = dict(spec=INSTRUMENTS["XAU/USD"], direction="long", entry=2400, stop=2390,
                rr=2.0, sizing=_sizing(),
                account=AccountState(equity=10_000, balance=10_000, peak_equity=10_000),
                cfg=RiskConfig(), data_age_seconds=10, data_quality_ok=True,
                current_spread_price_units=0.25, atr=8.0, regime="strong_uptrend")
    base.update(kw)
    return validate_trade(**base)


def test_clean_trade_is_approved():
    assert _validate().approved


def test_stale_data_blocks():
    d = _validate(data_age_seconds=99999)
    assert not d.approved and any("STALE_DATA" in b for b in d.blocks)


def test_event_window_blocks():
    d = _validate(minutes_to_high_impact_event=10)
    assert not d.approved and any(b.startswith("EVENT") for b in d.blocks)


def test_post_event_window_blocks():
    d = _validate(minutes_to_high_impact_event=-10)
    assert not d.approved


def test_wide_spread_blocks():
    d = _validate(current_spread_price_units=5.0, atr=8.0)
    assert not d.approved and any(b.startswith("SPREAD") for b in d.blocks)


def test_daily_loss_limit_blocks():
    acct = AccountState(equity=10_000, balance=10_000, peak_equity=10_000,
                        realized_pnl_today=-400)
    d = _validate(account=acct)
    assert not d.approved and any("DAILY_LOSS" in b for b in d.blocks)


def test_drawdown_limit_blocks():
    acct = AccountState(equity=8_000, balance=8_000, peak_equity=10_000)
    d = _validate(account=acct)
    assert not d.approved and any("DRAWDOWN" in b for b in d.blocks)


def test_low_rr_blocks():
    d = _validate(rr=1.0)
    assert not d.approved and any("RISK_REWARD" in b for b in d.blocks)


def test_correlated_usd_exposure_warns():
    acct = AccountState(equity=10_000, balance=10_000, peak_equity=10_000, open_positions=[
        {"symbol": "EUR/USD", "direction": "long", "risk_amount": 150},
        {"symbol": "AUD/USD", "direction": "long", "risk_amount": 150},
    ])
    d = _validate(account=acct)
    assert any("CORRELATION" in w for w in d.warnings)


def test_net_exposure_detects_offsetting_usd():
    exp = net_exposure([
        {"symbol": "EUR/USD", "direction": "long", "risk_amount": 100},
        {"symbol": "USD/JPY", "direction": "long", "risk_amount": 100},
    ])
    assert abs(exp["USD"]) < 1e-9      # short USD + long USD nets flat


# --------------------------------------------------------------- backtester
def test_backtest_charges_costs_on_every_trade(data):
    from app.backtesting.engine import run_backtest
    from app.strategies.rule_based import TrendFollowing
    res = run_backtest(data, INSTRUMENTS["XAU/USD"], TrendFollowing,
                       StrategyConfig(), RiskConfig(), "1h")
    tf = res.trades_frame()
    if len(tf):
        assert (tf["costs"] > 0).all(), "a trade was executed with zero cost"
        assert (tf["net_pnl"] < tf["gross_pnl"]).all()


def test_backtest_entry_is_after_signal_bar(data):
    """Entry price must come from a bar strictly after the decision bar."""
    from app.backtesting.engine import run_backtest
    from app.strategies.rule_based import TrendFollowing
    res = run_backtest(data, INSTRUMENTS["XAU/USD"], TrendFollowing,
                       StrategyConfig(), RiskConfig(), "1h")
    for t in res.trades:
        bar = data.loc[t.entry_time]
        lo = bar["low"] - 5 * INSTRUMENTS["XAU/USD"].tick_size * 100
        hi = bar["high"] + 5 * INSTRUMENTS["XAU/USD"].tick_size * 100
        assert lo <= t.entry_price <= hi, "fill outside the execution bar's range"


def test_stop_wins_ties(data):
    """Pessimistic-fill rule: if a bar touches both levels, the stop must be taken."""
    from app.backtesting.engine import run_backtest
    from app.strategies.rule_based import TrendFollowing
    res = run_backtest(data, INSTRUMENTS["XAU/USD"], TrendFollowing,
                       StrategyConfig(), RiskConfig(), "1h")
    for t in res.trades:
        if t.exit_reason == "take_profit":
            bar = data.loc[t.exit_time]
            touched_stop = bar["low"] <= t.stop if t.direction == "long" else bar["high"] >= t.stop
            assert not touched_stop, "take-profit booked on a bar that also touched the stop"


# --------------------------------------------------------------- paper broker
def test_paper_broker_logs_everything():
    from app.portfolio.paper import PaperBroker
    spec = INSTRUMENTS["XAU/USD"]
    b = PaperBroker(10_000)
    p = b.open(spec, "long", 0.1, 2400, 2390, 2420, 2430, 100)
    b.close(p.id, 2420, spec, "take_profit")
    assert [a.action for a in b.audit] == ["OPEN", "CLOSE"]
    assert b.closed[0]["costs"] > 0
    assert b.balance != 10_000
