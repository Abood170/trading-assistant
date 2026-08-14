# Build prompts for the remaining phases

Paste one block at a time into Claude Code from the repo root. Do them **in order** —
each assumes the previous is merged and its tests pass. Don't batch them; a phase
that ships without its tests is a phase you'll debug later at ten times the cost.

Rule for every phase: **if it isn't tested, it isn't done.**

---

## Phase A — Real market data (replaces the synthetic provider)

```
Read backend/app/data/base.py, providers.py and quality.py first.

Implement three real providers following the existing DataEnvelope contract:

1. BinanceCryptoProvider — extend the CcxtCryptoProvider sketch. Public OHLCV
   needs no key. Add pagination for fetching >1000 candles, exponential backoff
   on rate limits, and keep the existing "drop the still-forming candle" rule.
   Add fetch_funding_rate and fetch_open_interest.
2. ForexProvider — pick one REST vendor, key from env. Handle weekend gaps
   without flagging them as critical quality issues.
3. GoldProvider — XAU/USD spot from the same or a second vendor.

Every provider must: return UTC tz-aware index, sorted, deduplicated, run
validate_ohlcv before returning, and put the real source string in DataEnvelope.

Add a CandleRepository (SQLAlchemy) that upserts into the `candles` table from
db/schema.sql on (symbol, timeframe, ts, source), and a backfill script
scripts/backfill.py --symbol --timeframe --since.

Tests: mock the HTTP layer, assert the envelope contract, assert the incomplete
candle is dropped, assert idempotent upsert (running backfill twice gives the
same row count).
```

## Phase B — Real economic calendar and news

```
Read backend/app/data/context.py. Keep MacroContext and build_macro_context
exactly as they are — only replace StaticCalendarProvider and StaticNewsProvider
with real implementations behind the same interface.

Calendar: fetch into the economic_events table, normalise impact to
high/medium/low, store forecast/previous/actual. Deduplicate on
(ts, currency, title, source).

News: fetch into news_items. For sentiment start with a keyword/lexicon scorer,
NOT an LLM call per headline — record which scorer version produced each score
so it can be re-run. Map headlines to symbols via ASSET_SENSITIVITY.

Do not change the rule that news enters the score with a capped weight of 5 and
can never create a setup on its own.

Tests: an event 25 minutes ahead must block a signal; the same event 4 hours
ahead must produce a warning only; a stale calendar must degrade to "unknown"
rather than to "no events".
```

## Phase C — React dashboard

```
Create frontend/ with Vite + React + TypeScript + Tailwind + Recharts.
The API is documented at http://localhost:8000/docs.

Pages:
1. Market Overview — table of all instruments: price, regime, ADX, RSI, ATR
   percentile, spread, session status, next high-impact event. Row click opens (2).
2. Signal detail — render the Signal object in full. Supporting and contradicting
   evidence must be given EQUAL visual weight; the contradicting column is never
   collapsed or hidden behind a toggle. Show the score breakdown as a bar per
   category with its cap. Show data source, age and quality on every screen.
3. Portfolio — balance, equity, open positions, exposure by currency from
   /api/risk/status, correlation warnings.
4. Backtest — equity curve, drawdown curve, trade distribution, metrics table.
   If walk-forward data exists, show OOS metrics FIRST and in-sample second,
   greyed, labelled "in-sample (hypothesis only)".

Rules: never render a signal without its disclaimer; never use green/red styling
that implies a recommendation for a candidate that the risk engine blocked —
blocked candidates render greyed with the block reason on top.
```

## Phase D — Persistence for signals, backtests and paper trading

```
Wire db/schema.sql via SQLAlchemy + Alembic.

Every generated signal is persisted with its full evidence JSON, regime, macro
context, risk blocks and data provenance. Every backtest is persisted with its
strategy row (strategy_id, version, params, feature_set_version), the cost model
used, the data source and the git commit — a backtest that cannot be reproduced
exactly must be impossible to save.

Move PaperBroker state from memory into paper_accounts / paper_positions, keeping
the audit log append-only.

Test: run the same backtest config twice, assert byte-identical metrics; assert a
backtest row cannot be inserted without a strategy_ref and cost_model.
```

## Phase E — Currency strength and correlation (forex depth)

```
Add backend/app/features/currency_strength.py. Compute a strength index per
currency (USD EUR GBP JPY CHF AUD CAD NZD) from the majors matrix, normalised so
the components sum to zero. Add a rolling correlation matrix across all traded
instruments over a configurable window.

Feed BOTH into evidence only — strength enters as a max-10 macro evidence item,
correlation feeds the existing risk-engine correlation check by replacing the
static EXPOSURE_MAP weights with measured rolling correlation where enough data
exists (keep the static map as fallback).

Never let currency strength alone create a direction. Test that it can't.
```

## Phase F — Crypto depth (derivatives + order book)

```
Add funding rate, open interest, long/short ratio and liquidation data to the
derivatives_metrics table, plus periodic order-book snapshots.

Add evidence items: extreme funding as a contrarian *contradiction* (not a signal),
open-interest divergence, order-book imbalance. Cap the whole derivatives category
at 10 and label every one of them "descriptive, can be spoofed" in the evidence
detail string.

Test: an extreme funding rate must never raise a score, only lower it.
```

## Phase G — Monitoring and continuous evaluation

```
Add backend/app/monitoring/. Track per strategy per instrument: signals generated,
risk blocks by type, data quality failures by source, provider latency and outage
windows.

Add a weekly job comparing live/paper expectancy against the walk-forward
expectancy for the same strategy version, and raise an alert when realised
expectancy falls outside the Monte Carlo 5-95 band. Log it — do not auto-adjust
anything, and specifically never increase risk in response to good results.

Expose /api/monitoring/health and /api/monitoring/strategy/{id}/drift.
```

## Phase H — Machine learning (only after A–G, and only if walk-forward justifies it)

```
Precondition: a rule-based strategy with a documented walk-forward result on 2+
years of real data and stable parameters. If that doesn't exist, stop and say so
instead of building this.

Target: probability that TP1 is reached before SL within N bars — NOT price.
Features: the existing compute_features output, nothing new, so leakage stays
testable. Labels must be computed with an explicit forward shift in a separate
labelling module, never inside compute_features.

Models: logistic regression baseline, then LightGBM. Purged walk-forward CV with
an embargo period equal to the label horizon. Probability calibration. Persist
model artefacts with feature_set_version, training window and the exact params.

Ship it as one more evidence item capped at 15, sitting alongside the rule-based
evidence — not as a replacement for it. Report the model's out-of-sample Brier
score and calibration curve next to every prediction it produces.
```

---

## What to keep saying no to

- Live autonomous execution. Not in this repo, not this year.
- Removing costs "just to see the clean signal". The clean number is the lie.
- Re-optimising until walk-forward looks good. That is how overfitting is
  manufactured, and the `param_stability` verdict exists to catch it.
- Raising risk after a winning streak.
- Any wording anywhere in the codebase or UI that says accurate, guaranteed,
  risk-free, or predicts.
