-- =============================================================================
-- ⚠️  DEPRECATED — NO USAR PARA BOOTSTRAP
-- Este fichero quedó superseded por el runner de migraciones (Fase 1).
-- El esquema se construye ahora con:
--     DATABASE_URL=postgresql:///<db> python database/migrate.py
-- que aplica database/migrations/000_base.sql … 030 en orden, con ledger
-- idempotente (schema_migrations). 000_base.sql == este fichero SIN el bloque
-- model_shap_importance (recreado por 009_shap.sql tras crear model_runs en 004,
-- para evitar la FK forward que hacía fallar este models.sql en build limpio).
-- Conservado temporalmente como referencia histórica; se eliminará en un commit
-- posterior. Ver docs/DEPLOY_FASE1_BOOTSTRAP.md.
-- =============================================================================
-- ─────────────────────────────────────────────────────────────────────────────
-- models.sql — PostgreSQL schema for the financial data pipeline.
--
-- Tables:
--   market_features  : Daily OHLCV + macro + engineered features per ticker.
--   pipeline_runs    : Execution log for observability and debugging.
--
-- DESIGN NOTES:
--   - UNIQUE(ticker, date) enforces idempotency via ON CONFLICT ... DO UPDATE.
--   - Rolling window columns (vol_Nd, momentum_Nd) are hard-coded for the
--     DEFAULT windows [5, 10, 21, 63, 126, 252]. Changing windows requires
--     ALTER TABLE + a corresponding settings.yaml update.
--   - All NUMERIC precision is sized for financial data:
--       prices     : NUMERIC(18,6)   supports up to $999,999,999,999.999999
--       returns    : NUMERIC(18,10)  sufficient for daily returns and vol
--       macro      : NUMERIC(10,6)   yield spread in percentage points
--   - updated_at is managed by a trigger (never trust app-layer timestamps).
-- ─────────────────────────────────────────────────────────────────────────────

-- ─── Extensions ───────────────────────────────────────────────────────────────
-- Required for gen_random_uuid() if needed in future.
-- CREATE EXTENSION IF NOT EXISTS "pgcrypto";

-- ─────────────────────────────────────────────────────────────────────────────
-- TABLE: market_features
-- ─────────────────────────────────────────────────────────────────────────────
CREATE TABLE IF NOT EXISTS market_features (
    -- Primary key
    id              BIGSERIAL       PRIMARY KEY,

    -- Identity
    ticker          VARCHAR(20)     NOT NULL,
    date            DATE            NOT NULL,

    -- ─── OHLCV (raw from Yahoo Finance, split-adjusted) ───────────────────
    -- NOTE: adj_close incorporates dividends + splits retroactively.
    --       Re-downloading history will produce different adj_close values
    --       for past dates after a dividend event. See ARCHITECTURE_NOTES.md.
    open            NUMERIC(18, 6),
    high            NUMERIC(18, 6),
    low             NUMERIC(18, 6),
    close           NUMERIC(18, 6),
    adj_close       NUMERIC(18, 6)  NOT NULL,
    volume          BIGINT,

    -- ─── Macro features (FRED) ────────────────────────────────────────────
    -- T10Y3M: 10-Year minus 3-Month Treasury spread, in percentage points.
    -- NULL is valid: FRED may not have released data for this date yet.
    -- Forward-filled up to 5 business days in the pipeline.
    yield_spread_10y3m  NUMERIC(10, 6),

    -- ─── Return features ──────────────────────────────────────────────────
    -- Computed from adj_close. Both represent RETURN OF day t.
    -- For ML: shift these features by 1 when predicting return_{t+1}.
    --
    -- daily_return = (adj_close_t / adj_close_{t-1}) - 1
    -- log_return   = ln(adj_close_t / adj_close_{t-1})
    --
    -- The first row for a ticker always has NULL returns (no prior price).
    daily_return    NUMERIC(18, 10),
    log_return      NUMERIC(18, 10),

    -- ─── Pre-computed classification target ──────────────────────────────
    -- target_direction[t] = 1 if log_return[t+1] > 0, else 0.
    -- Stored for use as ML classification target ONLY.
    -- NEVER include in feature_cols — encodes future information.
    -- NULL for the most recent row (no t+1 available until next pipeline run).
    target_direction    SMALLINT        DEFAULT NULL,

    -- ─── Rolling Volatility ───────────────────────────────────────────────
    -- vol_Nd = rolling std of log_return over N trading days (ending at day t).
    -- RAW (not annualized). To annualize: vol_Nd * SQRT(252).
    -- min_periods = max(1, floor(N * 0.5)) — see settings.yaml.
    -- NULL when insufficient history (< min_periods observations available).
    vol_5d          NUMERIC(18, 10),
    vol_10d         NUMERIC(18, 10),
    vol_21d         NUMERIC(18, 10),
    vol_63d         NUMERIC(18, 10),
    vol_126d        NUMERIC(18, 10),
    vol_252d        NUMERIC(18, 10),

    -- ─── Rolling Momentum ─────────────────────────────────────────────────
    -- momentum_Nd = (adj_close_t / adj_close_{t-N}) - 1
    -- Represents the N-day price return as known at end of day t.
    -- NULL when fewer than N prior observations exist.
    momentum_5d     NUMERIC(18, 10),
    momentum_10d    NUMERIC(18, 10),
    momentum_21d    NUMERIC(18, 10),
    momentum_63d    NUMERIC(18, 10),
    momentum_126d   NUMERIC(18, 10),
    momentum_252d   NUMERIC(18, 10),

    -- ─── Technical Indicators ─────────────────────────────────────────────
    -- Momentum aliases with calendar-friendly names (identical formula to
    -- the momentum_Nd columns above; exposed separately for ML feature sets).
    -- mom_1m  = momentum_21d   (≈ 1 calendar month of trading days)
    -- mom_3m  = momentum_63d   (≈ 1 quarter)
    -- mom_6m  = momentum_126d  (≈ 2 quarters)
    -- mom_12m = momentum_252d  (≈ 1 year)
    mom_1m          DOUBLE PRECISION    DEFAULT NULL,
    mom_3m          DOUBLE PRECISION    DEFAULT NULL,
    mom_6m          DOUBLE PRECISION    DEFAULT NULL,
    mom_12m         DOUBLE PRECISION    DEFAULT NULL,

    -- mom_accel = mom_3m - mom_12m.  Positive → short-term momentum exceeds
    -- long-term; negative → long-term momentum dominates.
    mom_accel       DOUBLE PRECISION    DEFAULT NULL,

    -- MACD histogram normalized by price: (EMA12 - EMA26) / adj_close.
    -- Dimensionless; positive → short EMA above long EMA (bullish).
    macd_histogram  DOUBLE PRECISION    DEFAULT NULL,

    -- RSI with 14-period Wilder smoothing. Range [0, 100].
    -- > 70 → overbought; < 30 → oversold.
    rsi_14          DOUBLE PRECISION    DEFAULT NULL,

    -- Bull/Bear regime flag: 1.0 if adj_close > SMA(200), else 0.0.
    is_bull_regime  DOUBLE PRECISION    DEFAULT NULL,

    -- Signed distance of adj_close from its 50-day and 200-day simple moving
    -- averages, expressed as a fraction of the SMA value.
    -- dist_sma50  = (adj_close - SMA50)  / SMA50
    -- dist_sma200 = (adj_close - SMA200) / SMA200
    dist_sma50      DOUBLE PRECISION    DEFAULT NULL,
    dist_sma200     DOUBLE PRECISION    DEFAULT NULL,

    -- Distance below the 252-day rolling maximum price (always ≤ 0).
    -- dist_to_rolling_high = (adj_close - max_{252d}) / max_{252d}
    dist_to_rolling_high    DOUBLE PRECISION    DEFAULT NULL,

    -- Maximum drawdown within the trailing 63-trading-day (≈ 3-month) window.
    -- rolling_drawdown_3m = rolling_min_63d / rolling_max_63d - 1  (always ≤ 0).
    rolling_drawdown_3m     DOUBLE PRECISION    DEFAULT NULL,

    -- Position of adj_close within its 20-day Bollinger Bands (2σ), clipped
    -- to [0, 1]:  0 → at/below lower band; 0.5 → at SMA20; 1 → at/above upper band.
    bb_position     DOUBLE PRECISION    DEFAULT NULL,

    -- Volatility regime features (all derived from the 21-day rolling vol).
    -- vol_zscore   = (vol_21d - mean_{252d}(vol_21d)) / std_{252d}(vol_21d)
    -- vol_ratio_6m = vol_21d / mean_{126d}(vol_21d)
    -- vol_change_21d = pct_change of vol_21d over the trailing 21 trading days
    vol_zscore      DOUBLE PRECISION    DEFAULT NULL,
    vol_ratio_6m    DOUBLE PRECISION    DEFAULT NULL,
    vol_change_21d  DOUBLE PRECISION    DEFAULT NULL,

    -- ─── VIX-derived features (PARTE A) ──────────────────────────────────
    -- Source: FRED VIXCLS series via sentiment.py → merge_sentiment, then
    -- macro_features.compute_vix_features.  All NULL when sentiment disabled.
    --
    -- vix_level        : raw VIX daily close (= vix_close, stored separately
    --                    for ML feature-set clarity).
    -- vix_above_20/30  : binary regime flags (0.0 or 1.0).
    -- vix_ratio_6m     : VIX / rolling_mean_126d(VIX).  > 1 → fear above avg.
    -- vix_change_21d   : pct_change of VIX over 21 trading days.
    vix_level           DOUBLE PRECISION    DEFAULT NULL,
    vix_above_20        DOUBLE PRECISION    DEFAULT NULL,
    vix_above_30        DOUBLE PRECISION    DEFAULT NULL,
    vix_ratio_6m        DOUBLE PRECISION    DEFAULT NULL,
    vix_change_21d      DOUBLE PRECISION    DEFAULT NULL,

    -- ─── Macro-economic features (PARTE B) ───────────────────────────────
    -- fed_funds_rate       : FEDFUNDS (%), monthly FRED series forward-filled
    --                        to daily.  NULL if FRED_API_KEY unavailable.
    -- fed_funds_change_21d : fed_funds_rate(t) − fed_funds_rate(t−21) in pct-pts.
    -- fed_raising_cycle    : 1.0 if fed_funds_rate > fed_funds_rate 63d ago.
    -- tlt_return_21d       : 21-day price return of TLT (iShares 20+y Treasury).
    --                        Proxy for long-end bond market direction.
    -- gld_close_norm       : GLD (gold) closing price z-scored over 252-day
    --                        rolling window.  Positive → gold above avg (risk-off).
    fed_funds_rate          DOUBLE PRECISION    DEFAULT NULL,
    fed_funds_change_21d    DOUBLE PRECISION    DEFAULT NULL,
    fed_raising_cycle       DOUBLE PRECISION    DEFAULT NULL,
    tlt_return_21d          DOUBLE PRECISION    DEFAULT NULL,
    gld_close_norm          DOUBLE PRECISION    DEFAULT NULL,

    -- ─── Seasonal features (PARTE C) ────────────────────────────────────
    -- Computed deterministically from the date column in features.py.
    -- No external data required; always non-null.
    --
    -- is_january        : 1.0 if month = January  (January effect anomaly).
    -- is_december       : 1.0 if month = December  (Santa rally / tax-loss selling).
    -- is_may_to_october : 1.0 if May ≤ month ≤ October ("Sell in May" window).
    -- month_of_year     : integer month [1..12] cast to float.
    -- prev_day_was_down : 1.0 if the previous trading day's return was < 0.
    is_january              DOUBLE PRECISION    DEFAULT NULL,
    is_december             DOUBLE PRECISION    DEFAULT NULL,
    is_may_to_october       DOUBLE PRECISION    DEFAULT NULL,
    month_of_year           DOUBLE PRECISION    DEFAULT NULL,
    prev_day_was_down       DOUBLE PRECISION    DEFAULT NULL,

    -- ─── Metadata ─────────────────────────────────────────────────────────
    data_source     VARCHAR(50)     NOT NULL DEFAULT 'yahoo_finance',
    created_at      TIMESTAMPTZ     NOT NULL DEFAULT NOW(),
    updated_at      TIMESTAMPTZ     NOT NULL DEFAULT NOW(),

    -- ─── Constraints ──────────────────────────────────────────────────────
    CONSTRAINT market_features_ticker_date_uk   UNIQUE (ticker, date),
    CONSTRAINT market_features_adj_close_pos    CHECK  (adj_close > 0),
    CONSTRAINT market_features_volume_nonneg    CHECK  (volume IS NULL OR volume >= 0)
);

-- ─── Indexes ──────────────────────────────────────────────────────────────────
-- Primary access pattern: range scan by ticker + date descending (ML queries).
CREATE INDEX IF NOT EXISTS idx_mf_ticker_date
    ON market_features (ticker, date DESC);

-- Full date scan (cross-ticker queries, e.g., macro join validation).
CREATE INDEX IF NOT EXISTS idx_mf_date
    ON market_features (date DESC);

-- ─── Trigger: auto-update updated_at ──────────────────────────────────────────
CREATE OR REPLACE FUNCTION _set_updated_at()
RETURNS TRIGGER
LANGUAGE plpgsql AS $$
BEGIN
    NEW.updated_at = NOW();
    RETURN NEW;
END;
$$;

DROP TRIGGER IF EXISTS trg_market_features_updated_at ON market_features;
CREATE TRIGGER trg_market_features_updated_at
    BEFORE UPDATE ON market_features
    FOR EACH ROW
    EXECUTE FUNCTION _set_updated_at();


-- ─────────────────────────────────────────────────────────────────────────────
-- TABLE: pipeline_runs
-- Execution log: one row per (flow_run, ticker). Used for observability,
-- debugging incremental logic, and detecting partial failures.
-- ─────────────────────────────────────────────────────────────────────────────
CREATE TABLE IF NOT EXISTS pipeline_runs (
    id                  BIGSERIAL       PRIMARY KEY,

    -- Prefect flow run identifier (UUID string from Prefect context).
    flow_run_id         VARCHAR(64),

    ticker              VARCHAR(20)     NOT NULL,
    run_date            DATE            NOT NULL DEFAULT CURRENT_DATE,

    -- The latest date that existed in market_features BEFORE this run.
    last_date_before    DATE,

    -- Counts for this run.
    records_fetched     INTEGER         NOT NULL DEFAULT 0,
    records_upserted    INTEGER         NOT NULL DEFAULT 0,

    -- 'success' | 'partial' | 'failed' | 'skipped'
    status              VARCHAR(20)     NOT NULL DEFAULT 'running',

    started_at          TIMESTAMPTZ     NOT NULL DEFAULT NOW(),
    completed_at        TIMESTAMPTZ,

    -- Full error traceback if status = 'failed'.
    error_message       TEXT,

    CONSTRAINT pipeline_runs_status_ck CHECK (
        status IN ('running', 'success', 'partial', 'failed', 'skipped')
    )
);

CREATE INDEX IF NOT EXISTS idx_pr_run_date
    ON pipeline_runs (run_date DESC, ticker);


-- ─────────────────────────────────────────────────────────────────────────────
-- TABLE: model_shap_importance
-- SHAP feature importance per walk-forward fold, for tree-based models.
-- ─────────────────────────────────────────────────────────────────────────────
CREATE TABLE IF NOT EXISTS model_shap_importance (
    id              BIGSERIAL       PRIMARY KEY,
    model_run_id    BIGINT          REFERENCES model_runs(id) ON DELETE SET NULL,
    ticker          VARCHAR(20)     NOT NULL,
    model_name      VARCHAR(64)     NOT NULL,
    task_type       VARCHAR(32)     NOT NULL,
    fold_index      SMALLINT        NOT NULL,
    feature_name    VARCHAR(128)    NOT NULL,
    mean_abs_shap   NUMERIC(18, 10) NOT NULL,
    rank_in_fold    SMALLINT        NOT NULL,
    created_at      TIMESTAMPTZ     NOT NULL DEFAULT NOW(),

    CONSTRAINT shap_rank_positive CHECK (rank_in_fold >= 1),
    CONSTRAINT shap_mean_nonneg   CHECK (mean_abs_shap >= 0)
);

CREATE INDEX IF NOT EXISTS idx_shap_ticker_model
    ON model_shap_importance (ticker, model_name);

CREATE INDEX IF NOT EXISTS idx_shap_model_run
    ON model_shap_importance (model_run_id);


-- ─────────────────────────────────────────────────────────────────────────────
-- MIGRATION HELPERS
-- Run these ALTER TABLE statements when adding new rolling windows.
-- Example: adding window 504d (2 years)
-- ─────────────────────────────────────────────────────────────────────────────
-- ALTER TABLE market_features ADD COLUMN IF NOT EXISTS vol_504d      NUMERIC(18,10);
-- ALTER TABLE market_features ADD COLUMN IF NOT EXISTS momentum_504d NUMERIC(18,10);
