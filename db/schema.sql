-- ============================================================================
-- Multi-asset decision-support platform — schema
-- PostgreSQL 15+.  Uncomment the TimescaleDB blocks if the extension exists.
-- ============================================================================

CREATE TABLE instruments (
    symbol                  TEXT PRIMARY KEY,
    market                  TEXT NOT NULL CHECK (market IN ('crypto','forex','gold')),
    quote_currency          TEXT NOT NULL,
    tick_size               NUMERIC NOT NULL,
    pip_size                NUMERIC,
    contract_size           NUMERIC NOT NULL,
    min_size                NUMERIC NOT NULL,
    size_step               NUMERIC NOT NULL,
    max_leverage            NUMERIC NOT NULL DEFAULT 1,
    broker                  TEXT,                      -- specs are broker-specific
    spec                    JSONB NOT NULL DEFAULT '{}',
    updated_at              TIMESTAMPTZ NOT NULL DEFAULT now()
);

-- Raw market data. Provenance columns are mandatory, not optional metadata.
CREATE TABLE candles (
    symbol       TEXT NOT NULL REFERENCES instruments(symbol),
    timeframe    TEXT NOT NULL,
    ts           TIMESTAMPTZ NOT NULL,               -- candle OPEN time, UTC
    open         DOUBLE PRECISION NOT NULL,
    high         DOUBLE PRECISION NOT NULL,
    low          DOUBLE PRECISION NOT NULL,
    close        DOUBLE PRECISION NOT NULL,
    volume       DOUBLE PRECISION,
    bid          DOUBLE PRECISION,
    ask          DOUBLE PRECISION,
    source       TEXT NOT NULL,
    ingested_at  TIMESTAMPTZ NOT NULL DEFAULT now(),
    quality      TEXT NOT NULL DEFAULT 'unchecked',
    PRIMARY KEY (symbol, timeframe, ts, source),
    CONSTRAINT ohlc_sane CHECK (high >= low AND open BETWEEN low AND high
                                AND close BETWEEN low AND high AND low > 0)
);
CREATE INDEX idx_candles_lookup ON candles (symbol, timeframe, ts DESC);
-- SELECT create_hypertable('candles','ts', chunk_time_interval => INTERVAL '7 days');

CREATE TABLE data_quality_reports (
    id           BIGSERIAL PRIMARY KEY,
    symbol       TEXT NOT NULL,
    timeframe    TEXT NOT NULL,
    source       TEXT NOT NULL,
    checked_at   TIMESTAMPTZ NOT NULL DEFAULT now(),
    rows_checked INT NOT NULL,
    passed       BOOLEAN NOT NULL,
    issues       JSONB NOT NULL DEFAULT '[]'
);

CREATE TABLE order_book_snapshots (
    symbol      TEXT NOT NULL,
    ts          TIMESTAMPTZ NOT NULL,
    best_bid    DOUBLE PRECISION,
    best_ask    DOUBLE PRECISION,
    bid_volume  DOUBLE PRECISION,
    ask_volume  DOUBLE PRECISION,
    imbalance   DOUBLE PRECISION,
    source      TEXT NOT NULL,
    PRIMARY KEY (symbol, ts, source)
);

CREATE TABLE derivatives_metrics (          -- crypto only
    symbol         TEXT NOT NULL,
    ts             TIMESTAMPTZ NOT NULL,
    funding_rate   DOUBLE PRECISION,
    open_interest  DOUBLE PRECISION,
    long_short_ratio DOUBLE PRECISION,
    liquidations_usd DOUBLE PRECISION,
    source         TEXT NOT NULL,
    PRIMARY KEY (symbol, ts, source)
);

CREATE TABLE economic_events (
    id          BIGSERIAL PRIMARY KEY,
    ts          TIMESTAMPTZ NOT NULL,
    currency    TEXT NOT NULL,
    title       TEXT NOT NULL,
    impact      TEXT NOT NULL CHECK (impact IN ('high','medium','low')),
    forecast    TEXT, previous TEXT, actual TEXT,
    source      TEXT NOT NULL,
    UNIQUE (ts, currency, title, source)
);
CREATE INDEX idx_events_ts ON economic_events (ts, impact);

CREATE TABLE news_items (
    id          BIGSERIAL PRIMARY KEY,
    ts          TIMESTAMPTZ NOT NULL,
    headline    TEXT NOT NULL,
    url         TEXT,
    source      TEXT NOT NULL,
    sentiment   DOUBLE PRECISION,           -- -1..+1
    impact      TEXT NOT NULL DEFAULT 'low',
    symbols     TEXT[] NOT NULL DEFAULT '{}',
    raw         JSONB
);
CREATE INDEX idx_news_ts ON news_items (ts DESC);

-- Strategy versioning: a backtest that cannot be reproduced is worthless.
CREATE TABLE strategies (
    id          BIGSERIAL PRIMARY KEY,
    strategy_id TEXT NOT NULL,
    version     TEXT NOT NULL,
    params      JSONB NOT NULL,
    feature_set_version TEXT NOT NULL,
    description TEXT,
    created_at  TIMESTAMPTZ NOT NULL DEFAULT now(),
    UNIQUE (strategy_id, version, params)
);

CREATE TABLE signals (
    id              BIGSERIAL PRIMARY KEY,
    generated_at    TIMESTAMPTZ NOT NULL DEFAULT now(),
    symbol          TEXT NOT NULL REFERENCES instruments(symbol),
    market          TEXT NOT NULL,
    timeframe       TEXT NOT NULL,
    strategy_ref    BIGINT REFERENCES strategies(id),
    state           TEXT NOT NULL,
    direction       TEXT,
    score           INT NOT NULL,
    entry_low       DOUBLE PRECISION, entry_high DOUBLE PRECISION,
    stop            DOUBLE PRECISION, tp1 DOUBLE PRECISION, tp2 DOUBLE PRECISION,
    rr_tp1          DOUBLE PRECISION, rr_tp2 DOUBLE PRECISION,
    position_size   DOUBLE PRECISION, size_unit TEXT,
    risk_amount     DOUBLE PRECISION, risk_pct DOUBLE PRECISION,
    max_loss        DOUBLE PRECISION,
    supporting      JSONB NOT NULL DEFAULT '[]',
    contradicting   JSONB NOT NULL DEFAULT '[]',
    score_breakdown JSONB NOT NULL DEFAULT '{}',
    regime          JSONB NOT NULL DEFAULT '{}',
    mtf_alignment   JSONB NOT NULL DEFAULT '{}',
    macro_context   JSONB NOT NULL DEFAULT '{}',
    risk_blocks     JSONB NOT NULL DEFAULT '[]',
    news_warnings   JSONB NOT NULL DEFAULT '[]',
    invalidation    TEXT,
    data_source     TEXT, data_ts TIMESTAMPTZ, data_age_seconds DOUBLE PRECISION,
    data_quality    TEXT
);
CREATE INDEX idx_signals_lookup ON signals (symbol, timeframe, generated_at DESC);

CREATE TABLE backtests (
    id              BIGSERIAL PRIMARY KEY,
    strategy_ref    BIGINT NOT NULL REFERENCES strategies(id),
    symbol          TEXT NOT NULL,
    timeframe       TEXT NOT NULL,
    period_start    TIMESTAMPTZ NOT NULL,
    period_end      TIMESTAMPTZ NOT NULL,
    data_source     TEXT NOT NULL,
    cost_model      JSONB NOT NULL,             -- spread/slippage/fees/swap assumptions
    risk_config     JSONB NOT NULL,
    metrics         JSONB NOT NULL,
    equity_curve    JSONB,
    kind            TEXT NOT NULL DEFAULT 'in_sample'
                    CHECK (kind IN ('in_sample','walk_forward','out_of_sample','monte_carlo')),
    git_commit      TEXT,
    created_at      TIMESTAMPTZ NOT NULL DEFAULT now()
);

CREATE TABLE backtest_trades (
    id            BIGSERIAL PRIMARY KEY,
    backtest_id   BIGINT NOT NULL REFERENCES backtests(id) ON DELETE CASCADE,
    symbol        TEXT NOT NULL,
    direction     TEXT NOT NULL,
    entry_time    TIMESTAMPTZ NOT NULL, entry_price DOUBLE PRECISION NOT NULL,
    exit_time     TIMESTAMPTZ, exit_price DOUBLE PRECISION,
    size          DOUBLE PRECISION NOT NULL,
    stop          DOUBLE PRECISION, tp1 DOUBLE PRECISION, tp2 DOUBLE PRECISION,
    gross_pnl     DOUBLE PRECISION, costs DOUBLE PRECISION, net_pnl DOUBLE PRECISION,
    r_multiple    DOUBLE PRECISION, exit_reason TEXT, bars_held INT,
    score         INT, regime TEXT
);
CREATE INDEX idx_bt_trades ON backtest_trades (backtest_id);

-- Paper trading
CREATE TABLE paper_accounts (
    id            BIGSERIAL PRIMARY KEY,
    user_id       BIGINT NOT NULL,
    currency      TEXT NOT NULL DEFAULT 'USD',
    starting_balance NUMERIC NOT NULL,
    balance       NUMERIC NOT NULL,
    peak_equity   NUMERIC NOT NULL,
    created_at    TIMESTAMPTZ NOT NULL DEFAULT now()
);

CREATE TABLE paper_positions (
    id            BIGSERIAL PRIMARY KEY,
    account_id    BIGINT NOT NULL REFERENCES paper_accounts(id),
    signal_id     BIGINT REFERENCES signals(id),
    symbol        TEXT NOT NULL, direction TEXT NOT NULL,
    size          DOUBLE PRECISION NOT NULL, entry_price DOUBLE PRECISION NOT NULL,
    stop          DOUBLE PRECISION, tp1 DOUBLE PRECISION, tp2 DOUBLE PRECISION,
    risk_amount   DOUBLE PRECISION, costs DOUBLE PRECISION NOT NULL DEFAULT 0,
    opened_at     TIMESTAMPTZ NOT NULL DEFAULT now(),
    closed_at     TIMESTAMPTZ, exit_price DOUBLE PRECISION,
    net_pnl       DOUBLE PRECISION, exit_reason TEXT,
    status        TEXT NOT NULL DEFAULT 'open' CHECK (status IN ('open','closed'))
);

-- Append-only audit trail. Revoke UPDATE/DELETE from the app role.
CREATE TABLE audit_log (
    id          BIGSERIAL PRIMARY KEY,
    ts          TIMESTAMPTZ NOT NULL DEFAULT now(),
    user_id     BIGINT,
    action      TEXT NOT NULL,
    entity      TEXT, entity_id TEXT,
    detail      JSONB NOT NULL DEFAULT '{}',
    ip          INET
);
CREATE INDEX idx_audit_ts ON audit_log (ts DESC);

CREATE TABLE users (
    id            BIGSERIAL PRIMARY KEY,
    email         TEXT UNIQUE NOT NULL,
    password_hash TEXT NOT NULL,             -- argon2id
    role          TEXT NOT NULL DEFAULT 'user',
    risk_profile  JSONB NOT NULL DEFAULT '{}',
    created_at    TIMESTAMPTZ NOT NULL DEFAULT now(),
    last_login_at TIMESTAMPTZ
);
