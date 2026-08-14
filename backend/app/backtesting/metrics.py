"""
Performance metrics.

Return alone is not evidence. Every report here pairs return with drawdown,
expectancy and trade count, because a 200% return on 11 trades is noise.
"""
from __future__ import annotations

from typing import Dict, Optional

import numpy as np
import pandas as pd

PERIODS_PER_YEAR = {"1m": 525_600, "5m": 105_120, "15m": 35_040,
                    "30m": 17_520, "1h": 8_760, "4h": 2_190, "1d": 365}


def calculate_max_drawdown(equity: pd.Series) -> Dict[str, float]:
    if equity.empty:
        return {"max_drawdown_pct": 0.0, "avg_drawdown_pct": 0.0, "max_dd_duration_bars": 0}
    peak = equity.cummax()
    dd = (equity - peak) / peak * 100
    under = dd < 0
    durations, run = [], 0
    for flag in under:
        run = run + 1 if flag else 0
        if not flag and run:
            durations.append(run)
        elif flag:
            durations.append(run) if False else None
    longest = 0
    run = 0
    for flag in under:
        run = run + 1 if flag else 0
        longest = max(longest, run)
    return {
        "max_drawdown_pct": float(-dd.min()),
        "avg_drawdown_pct": float(-dd[dd < 0].mean()) if (dd < 0).any() else 0.0,
        "max_dd_duration_bars": int(longest),
    }


def calculate_sharpe(returns: pd.Series, periods_per_year: int, rf: float = 0.0) -> float:
    r = returns.dropna()
    if len(r) < 2 or r.std(ddof=1) == 0:
        return 0.0
    excess = r - rf / periods_per_year
    return float(excess.mean() / r.std(ddof=1) * np.sqrt(periods_per_year))


def calculate_sortino(returns: pd.Series, periods_per_year: int, rf: float = 0.0) -> float:
    r = returns.dropna()
    if len(r) < 2:
        return 0.0
    downside = r[r < 0]
    dd = downside.std(ddof=1)
    if dd == 0 or np.isnan(dd):
        return 0.0
    excess = r - rf / periods_per_year
    return float(excess.mean() / dd * np.sqrt(periods_per_year))


def calculate_profit_factor(pnl: pd.Series) -> float:
    wins = pnl[pnl > 0].sum()
    losses = -pnl[pnl < 0].sum()
    if losses == 0:
        return float("inf") if wins > 0 else 0.0
    return float(wins / losses)


def calculate_expectancy(pnl: pd.Series) -> float:
    return 0.0 if pnl.empty else float(pnl.mean())


def summarize(result, timeframe: str = "1h", initial_equity: Optional[float] = None) -> Dict:
    eq = result.equity_curve
    tf = result.trades_frame()
    ppy = PERIODS_PER_YEAR.get(timeframe, 8760)

    if eq.empty:
        return {"error": "empty equity curve"}
    start_eq = initial_equity if initial_equity is not None else float(eq.iloc[0])
    end_eq = float(eq.iloc[-1])
    rets = eq.pct_change().dropna()

    years = max((eq.index[-1] - eq.index[0]).total_seconds() / (365.25 * 24 * 3600), 1e-9)
    cagr = (end_eq / start_eq) ** (1 / years) - 1 if start_eq > 0 and end_eq > 0 else float("nan")
    dd = calculate_max_drawdown(eq)

    out = {
        "start_equity": round(start_eq, 2),
        "end_equity": round(end_eq, 2),
        "total_return_pct": round((end_eq / start_eq - 1) * 100, 2),
        "cagr_pct": round(cagr * 100, 2),
        "sharpe": round(calculate_sharpe(rets, ppy), 2),
        "sortino": round(calculate_sortino(rets, ppy), 2),
        "max_drawdown_pct": round(dd["max_drawdown_pct"], 2),
        "avg_drawdown_pct": round(dd["avg_drawdown_pct"], 2),
        "max_dd_duration_bars": dd["max_dd_duration_bars"],
        "calmar": round((cagr * 100) / dd["max_drawdown_pct"], 2) if dd["max_drawdown_pct"] > 0 else None,
        "annualised_vol_pct": round(float(rets.std(ddof=1) * np.sqrt(ppy) * 100), 2) if len(rets) > 2 else 0.0,
        "trades": int(len(tf)),
    }

    if len(tf):
        pnl = tf["net_pnl"]
        wins, losses = pnl[pnl > 0], pnl[pnl <= 0]
        out.update({
            "win_rate_pct": round(len(wins) / len(pnl) * 100, 2),
            "loss_rate_pct": round(len(losses) / len(pnl) * 100, 2),
            "profit_factor": round(calculate_profit_factor(pnl), 2),
            "expectancy_currency": round(calculate_expectancy(pnl), 2),
            "expectancy_r": round(float(tf["r_multiple"].mean()), 3),
            "avg_win": round(float(wins.mean()), 2) if len(wins) else 0.0,
            "avg_loss": round(float(losses.mean()), 2) if len(losses) else 0.0,
            "largest_loss": round(float(pnl.min()), 2),
            "total_costs": round(float(tf["costs"].sum()), 2),
            "cost_pct_of_gross": (round(float(tf["costs"].sum() / abs(tf["gross_pnl"].sum()) * 100), 2)
                                  if tf["gross_pnl"].sum() != 0 else None),
            "avg_bars_held": round(float(tf["bars_held"].mean()), 1),
            "exposure_pct": round(float(tf["bars_held"].sum() / len(eq) * 100), 2),
        })
        by_reason = tf["exit_reason"].value_counts().to_dict()
        out["exits"] = {k: int(v) for k, v in by_reason.items()}
        if "regime" in tf:
            out["pnl_by_regime"] = {k: round(float(v), 2)
                                    for k, v in tf.groupby("regime")["net_pnl"].sum().items()}
        tf = tf.copy()
        tf["hour"] = pd.to_datetime(tf["entry_time"]).dt.hour
        out["pnl_by_hour_utc"] = {int(k): round(float(v), 2)
                                  for k, v in tf.groupby("hour")["net_pnl"].sum().items()}
    else:
        out["note"] = "no trades taken — check `skipped` counters for the reason"

    out["skipped_reasons"] = dict(sorted(result.skipped.items(), key=lambda x: -x[1])[:10])
    if getattr(result, "open_at_end", None) is not None:
        t = result.open_at_end
        out["position_open_at_end"] = {
            "direction": t.direction, "entry_time": str(t.entry_time),
            "bars_held": t.bars_held,
            "note": "unrealised — excluded from every metric above"}
    out["reliability_note"] = (
        "Fewer than ~100 trades makes every metric here statistically fragile. "
        "In-sample results are not evidence; only walk-forward out-of-sample results are."
        if out["trades"] < 100 else
        "Evaluate alongside walk-forward and Monte Carlo output before trusting these numbers."
    )
    return out
