# Multi-Asset Decision Support Platform

A research and decision-support system for **crypto, forex and gold**. It produces
structured trade *candidates* with evidence for and against, position sizing, and a
risk verdict — not `BUY` / `SELL`.

It does **not** execute trades, predict prices, or claim an edge.

```bash
pip install -r requirements.txt
python run_demo.py          # full pipeline, no API keys, no network
pytest tests/ -q            # 31 tests, incl. look-ahead regression tests
cd backend && uvicorn app.api.main:app --reload    # http://localhost:8000/docs
```

---

## What is actually built here

| Component | Status | File |
|---|---|---|
| Provider abstractions + data envelope | done | `data/base.py` |
| Data quality gate (12 checks) | done | `data/quality.py` |
| Synthetic / CSV / ccxt providers | done | `data/providers.py` |
| Indicator library (pure pandas) | done | `indicators/core.py` |
| Versioned feature engine | done | `features/engine.py` |
| Market regime engine | done | `regime/detector.py` |
| 3 rule-based strategies | done | `strategies/rule_based.py` |
| Signal generator + scoring | done | `signals/generator.py` |
| Position sizing (crypto/fx/gold) | done | `risk/sizing.py` |
| Centralised risk engine (13 checks) | done | `risk/engine.py` |
| Backtester with full cost model | done | `backtesting/engine.py` |
| Metrics | done | `backtesting/metrics.py` |
| Walk-forward + Monte Carlo | done | `backtesting/validation.py` |
| Paper broker + audit log | done | `portfolio/paper.py` |
| REST API | done | `api/main.py` |
| Database schema | done | `db/schema.sql` |
| News / calendar | **interfaces only** — static providers, no real feed | `data/context.py` |
| On-chain, order-book, currency strength | **not built** — sketched in `providers.py` | — |
| React dashboard | **not built** — see `PHASES.md` | — |
| ML layer | **not built, and should stay that way for now** | — |

Nothing above is marked done unless it runs and is covered by a test.

---

## The five decisions that matter

**1. The risk engine runs last and can only downgrade.**
There is no code path where a high score overrides a risk block. `generate_signal()`
computes evidence, sizes the position, then hands the whole thing to `validate_trade()`,
which returns blocks. Blocks are final.

**2. Strategies return evidence, not directions.**
A strategy emits `supporting` and `contradicting` evidence with weights and a
structural stop. Scoring happens downstream with per-category caps, so no single
dimension can produce a 90. That's why the score is labelled *setup alignment*
and never *probability*.

**3. Regime is a gate, not an input.**
Each strategy declares `allowed_regimes`. Mean reversion is structurally incapable
of firing during a confirmed trend — not by a penalty, by refusal.

**4. Look-ahead prevention is enforced by tests, not by care.**
- No `shift(-n)`, no `center=True` outside the deliberately-reshifted swing
  detector, no `bfill` in the indicator module — asserted by a test that parses the AST.
- Swing points are shifted forward by `lookback` so a swing is only visible once confirmed.
- `donchian()` excludes the current bar.
- The backtester decides at the **close of bar i** and fills at the **open of bar i+1**.
- `test_features_stable_under_truncation` recomputes features on truncated history
  and asserts the shared bars are bit-identical.

**5. There is no zero-cost mode.**
Spread, slippage, commission/fees and swap/funding are charged on every trade in
both the backtester and the paper broker, using the same functions. A test asserts
`costs > 0` on every executed trade. If a bar touches both stop and target, the
**stop** is taken — intrabar sequence is unknowable from OHLC.

---

## Architecture

```
Providers (crypto / forex / gold / news / calendar)
        │   DataEnvelope: frame + source + timestamp + quality
        ▼
Data quality gate ──── critical issue ──▶ NO_TRADE (hard stop)
        ▼
Feature engine (versioned, no leakage)
        ▼
Regime engine ──── gates which strategies may run
        ▼
Strategy: evidence for / evidence against / structural stop
        ▼
MTF alignment (4H trend → 1H structure → 15M entry)
        ▼
Macro context (calendar + news, capped weight)
        ▼
Scoring (per-category caps) → levels → R:R
        ▼
Position sizing (asset-class specific, cost aware)
        ▼
RISK ENGINE ◀── final authority, downgrade only
        ▼
Signal ──▶ Backtest │ Walk-forward │ Monte Carlo │ Paper │ Dashboard
```

## Stack

Python 3.11+, FastAPI, pandas/NumPy, Pydantic, PostgreSQL (+TimescaleDB for candles),
Redis, Docker Compose. React + TypeScript + Vite + Tailwind + Recharts for the
dashboard (not built yet). Indicators are hand-written in pandas so there is no
TA-Lib build step and every formula is auditable.

## Layout

```
backend/app/
  config/settings.py       instrument specs, risk limits, strategy params
  data/                    base.py providers.py quality.py context.py
  indicators/core.py       SMA EMA RSI MACD ATR ADX BB Stoch ROC HV structure donchian
  features/engine.py       compute_features(), FEATURE_SET_VERSION
  regime/detector.py       10 regimes
  strategies/              base.py rule_based.py (trend / breakout / mean reversion)
  signals/                 schemas.py generator.py
  risk/                    sizing.py engine.py
  portfolio/paper.py       paper broker + audit log
  backtesting/             engine.py metrics.py validation.py
  api/main.py              REST
db/schema.sql              PostgreSQL / TimescaleDB
tests/test_core.py         31 tests
run_demo.py                end-to-end demo
PHASES.md                  build prompts for what's left
```

## API

```
GET  /api/markets                        GET  /api/markets/{symbol}/candles
GET  /api/markets/{symbol}/indicators    GET  /api/economic-calendar
POST /api/signals/generate               POST /api/backtests
POST /api/paper/orders                   GET  /api/paper/portfolio
GET  /api/paper/positions                GET  /api/paper/trades
GET  /api/risk/status                    GET  /api/audit/logs
```

There is deliberately no live-order endpoint.

---

## Position sizing, verified

| Instrument | Entry | Stop | Equity | Risk | Size | Verified by |
|---|---|---|---|---|---|---|
| XAU/USD | 2400.00 | 2390.00 | $10,000 | 1% | 0.10 lots | `test_gold_sizing_pip_math` |
| EUR/USD | 1.1000 | 1.0950 | $10,000 | 1% | 0.20 lots | `test_forex_sizing_pip_math` |
| BTC/USDT | 60,000 | 58,800 | $10,000 | 1% | 0.0833 BTC | `test_crypto_sizing_respects_risk_budget` |

Contract specs in `INSTRUMENTS` are **examples**. Replace them with your broker's
real specification sheet before any number here means anything. Size is always
rounded **down** to the venue's step, never up.

---

## What this system cannot do

- It has no predictive edge. The three strategies are textbook baselines whose job
  is to be a benchmark for anything you build later, and to prove the plumbing.
- The demo runs on **synthetic data**. Every number it prints is a plumbing check.
  A synthetic random walk with regime blocks is not a market.
- Walk-forward on the demo data reports **unstable parameters** — that is the
  system working correctly: it is telling you the "edge" is noise. Expect the same
  verdict on real data until proven otherwise.
- News and calendar are static in-memory stubs. Until a real feed is wired, the
  event blocking is untested against reality.
- Paper trading excludes requotes, partial fills, liquidity gaps and broker-side
  rejections. It validates process, not profitability.

## Before this touches money

1. Replace synthetic with a real provider and store 2+ years across several regimes.
2. Replace example contract specs with your broker's actual sheet.
3. Walk-forward. If `param_stability` says unstable, the strategy is not ready —
   no amount of re-optimisation fixes that; it *is* the diagnosis.
4. Monte Carlo with a cost shock. If the 5th-percentile outcome is a loss, size
   against that number or don't trade it.
5. Paper trade for months, then compare paper results to the backtest. A gap means
   the cost model is wrong.
6. Only then discuss live integration — with per-order confirmation, a kill switch,
   read-only keys for data, withdrawal permissions disabled, and hard daily loss caps.

## Security

No secret is ever hard-coded; everything comes from env (`.env.example`). Exchange
keys for data should be read-only with withdrawals disabled. `LIVE_TRADING_ENABLED`
exists as a flag that stays `false` until a reviewed decision changes it. The
`audit_log` table is append-only by intent — revoke UPDATE/DELETE from the app role.

---

Historical performance does not guarantee future results. Backtesting is not proof
of profitability. A high win rate does not mean a profitable system. Leverage
increases risk. This is software for thinking with, not a source of financial advice.
