"""
Walk-forward validation and Monte Carlo robustness.

An in-sample backtest is a hypothesis. Only the concatenated out-of-sample
segments produced here count as evidence, and even those are one sample path.
"""
from __future__ import annotations

import itertools
from dataclasses import dataclass, field
from typing import Dict, Iterable, List, Optional

import numpy as np
import pandas as pd

from ..config.settings import InstrumentSpec, RiskConfig, StrategyConfig
from .engine import run_backtest
from .metrics import summarize


@dataclass
class WalkForwardFold:
    fold: int
    train_start: pd.Timestamp
    train_end: pd.Timestamp
    test_start: pd.Timestamp
    test_end: pd.Timestamp
    best_params: Dict
    train_metric: float
    test_metrics: Dict


@dataclass
class WalkForwardResult:
    folds: List[WalkForwardFold] = field(default_factory=list)
    oos_trades: pd.DataFrame = field(default_factory=pd.DataFrame)
    summary: Dict = field(default_factory=dict)


def _objective(metrics: Dict) -> float:
    """
    Optimisation target. Deliberately NOT total return: it rewards risk-adjusted
    performance and penalises low trade counts, which is what stops the optimiser
    from selecting a lucky 4-trade parameter set.
    """
    if metrics.get("trades", 0) < 10:
        return -1e9
    sharpe = metrics.get("sharpe", 0) or 0
    dd = max(metrics.get("max_drawdown_pct", 0) or 0, 1.0)
    exp_r = metrics.get("expectancy_r", 0) or 0
    return float(sharpe * 0.5 + exp_r * 2.0 - dd / 100)


def walk_forward(df: pd.DataFrame, spec: InstrumentSpec, strategy_cls,
                 base_cfg: StrategyConfig, risk_cfg: RiskConfig,
                 param_grid: Optional[Dict[str, Iterable]] = None,
                 timeframe: str = "1h",
                 train_bars: int = 3000, test_bars: int = 750,
                 step_bars: Optional[int] = None,
                 htf_df: Optional[pd.DataFrame] = None) -> WalkForwardResult:
    step_bars = step_bars or test_bars
    param_grid = param_grid or {}
    keys = list(param_grid.keys())
    combos = list(itertools.product(*param_grid.values())) if keys else [()]

    res = WalkForwardResult()
    all_oos = []
    fold = 0
    start = 0
    while start + train_bars + test_bars <= len(df):
        train = df.iloc[start:start + train_bars]
        test = df.iloc[start + train_bars - 300:start + train_bars + test_bars]  # 300 bars warmup overlap

        best, best_score, best_metrics = None, -np.inf, {}
        for combo in combos:
            cfg = StrategyConfig(**base_cfg.__dict__)
            for k, v in zip(keys, combo):
                setattr(cfg, k, v)
            r = run_backtest(train, spec, strategy_cls, cfg, risk_cfg, timeframe, htf_df)
            m = summarize(r, timeframe, risk_cfg.account_equity)
            s = _objective(m)
            if s > best_score:
                best, best_score, best_metrics = dict(zip(keys, combo)), s, m

        cfg = StrategyConfig(**base_cfg.__dict__)
        for k, v in (best or {}).items():
            setattr(cfg, k, v)
        r_test = run_backtest(test, spec, strategy_cls, cfg, risk_cfg, timeframe, htf_df, warmup=300)
        m_test = summarize(r_test, timeframe, risk_cfg.account_equity)

        res.folds.append(WalkForwardFold(
            fold=fold, train_start=train.index[0], train_end=train.index[-1],
            test_start=test.index[300] if len(test) > 300 else test.index[0],
            test_end=test.index[-1], best_params=best or {},
            train_metric=round(best_score, 4), test_metrics=m_test))
        tfr = r_test.trades_frame()
        if len(tfr):
            tfr["fold"] = fold
            all_oos.append(tfr)

        fold += 1
        start += step_bars

    if all_oos:
        res.oos_trades = pd.concat(all_oos, ignore_index=True)
        pnl = res.oos_trades["net_pnl"]
        r_mult = res.oos_trades["r_multiple"]
        res.summary = {
            "folds": fold,
            "oos_trades": int(len(pnl)),
            "oos_total_pnl": round(float(pnl.sum()), 2),
            "oos_expectancy_r": round(float(r_mult.mean()), 3),
            "oos_win_rate_pct": round(float((pnl > 0).mean() * 100), 2),
            "oos_profit_factor": (round(float(pnl[pnl > 0].sum() / -pnl[pnl < 0].sum()), 2)
                                  if (pnl < 0).any() else None),
            "profitable_folds": int(sum(1 for f in res.folds
                                        if f.test_metrics.get("total_return_pct", 0) > 0)),
            "param_stability": _param_stability(res.folds),
        }
    else:
        res.summary = {"folds": fold, "oos_trades": 0,
                       "note": "no out-of-sample trades — strategy or filters are too restrictive"}
    return res


def _param_stability(folds: List[WalkForwardFold]) -> Dict:
    """If the optimiser picks wildly different parameters each fold, the edge is noise."""
    if not folds or not folds[0].best_params:
        return {}
    out = {}
    for k in folds[0].best_params:
        vals = [f.best_params.get(k) for f in folds]
        uniq = len(set(vals))
        out[k] = {"values": vals, "distinct": uniq,
                  "verdict": "stable" if uniq <= max(1, len(folds) // 3) else "unstable — likely overfit"}
    return out


# ---------------------------------------------------------------------------
# Monte Carlo
# ---------------------------------------------------------------------------
def monte_carlo(trade_pnl: pd.Series, initial_equity: float, n_runs: int = 2000,
                cost_shock_pct: float = 0.0, seed: int = 7) -> Dict:
    """
    Resample the realised trade sequence to see how much of the equity curve was
    ordering luck. `cost_shock_pct` inflates every cost/loss to test cost sensitivity.
    """
    rng = np.random.default_rng(seed)
    pnl = trade_pnl.dropna().to_numpy(dtype=float)
    if len(pnl) < 5:
        return {"error": "not enough trades for Monte Carlo"}
    if cost_shock_pct:
        pnl = pnl - np.abs(pnl) * (cost_shock_pct / 100.0)

    finals, max_dds, ruins = [], [], 0
    for _ in range(n_runs):
        shuffled = rng.choice(pnl, size=len(pnl), replace=True)
        eq = initial_equity + np.cumsum(shuffled)
        peak = np.maximum.accumulate(np.concatenate([[initial_equity], eq]))[1:]
        dd = (peak - eq) / peak * 100
        finals.append(eq[-1])
        max_dds.append(dd.max())
        if eq.min() <= initial_equity * 0.5:
            ruins += 1

    finals, max_dds = np.array(finals), np.array(max_dds)
    return {
        "runs": n_runs,
        "cost_shock_pct": cost_shock_pct,
        "median_final_equity": round(float(np.median(finals)), 2),
        "p5_final_equity": round(float(np.percentile(finals, 5)), 2),
        "p95_final_equity": round(float(np.percentile(finals, 95)), 2),
        "prob_profitable": round(float((finals > initial_equity).mean()), 3),
        "median_max_drawdown_pct": round(float(np.median(max_dds)), 2),
        "p95_max_drawdown_pct": round(float(np.percentile(max_dds, 95)), 2),
        "prob_50pct_loss": round(ruins / n_runs, 4),
        "interpretation": ("The p95 drawdown is the number to size against, not the median. "
                           "A strategy whose 5th-percentile outcome is a loss is not robust, "
                           "however good the headline backtest looked."),
    }
