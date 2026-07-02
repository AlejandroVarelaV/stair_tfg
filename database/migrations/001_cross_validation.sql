-- ─────────────────────────────────────────────────────────────────────────────
-- migration_cross_validation.sql
-- Adds cross_source_validation table to store per-field comparison results
-- between yfinance (primary) and AlphaVantage (secondary).
--
-- Run once:
--   psql -d market_data -f database/migration_cross_validation.sql
-- ─────────────────────────────────────────────────────────────────────────────

-- ─── Add validation columns to market_features ───────────────────────────────
-- data_quality: overall validation status for this row.
--   'unvalidated' : not yet compared against secondary source (default)
--   'ok'          : all fields within tolerance thresholds
--   'warning'     : adj_close or volume differ beyond threshold, close ok
--   'discrepancy' : close differs → real data quality concern, review required
ALTER TABLE market_features
    ADD COLUMN IF NOT EXISTS data_quality   VARCHAR(20) NOT NULL DEFAULT 'unvalidated',
    ADD COLUMN IF NOT EXISTS validated_at   TIMESTAMPTZ;

ALTER TABLE market_features
    ADD CONSTRAINT market_features_data_quality_ck
    CHECK (data_quality IN ('unvalidated', 'ok', 'warning', 'discrepancy'));

-- Partial index: data_quality column omitted from the index definition
-- because the WHERE clause already fixes its value to 'unvalidated'.
-- Including it would be redundant and waste index storage.
CREATE INDEX IF NOT EXISTS idx_mf_data_quality
    ON market_features (ticker, date DESC)
    WHERE data_quality = 'unvalidated';


-- ─── Table: cross_source_validation ──────────────────────────────────────────
-- One row per (ticker, date, field_name) comparison.
-- A single trading day for SPY generates 3 rows: close, adj_close, volume.
--
-- DESIGN NOTES:
--   - Separate table (not columns in market_features) to keep the validation
--     audit trail independent of the price data. If market_features is ever
--     rebuilt from scratch, the validation history is preserved here.
--   - pct_diff = (value_secondary - value_primary) / value_primary * 100
--     Positive: AlphaVantage is higher. Negative: AlphaVantage is lower.
--   - status per field:
--       'ok'          : |pct_diff| <= threshold for this field
--       'warning'     : threshold < |pct_diff| <= 2x threshold
--       'discrepancy' : |pct_diff| > 2x threshold → manual review required
--   - The overall data_quality in market_features is the worst status across
--     all fields for that (ticker, date).
-- ─────────────────────────────────────────────────────────────────────────────
CREATE TABLE IF NOT EXISTS cross_source_validation (
    id                  BIGSERIAL       PRIMARY KEY,

    ticker              VARCHAR(20)     NOT NULL,
    date                DATE            NOT NULL,

    -- Which field was compared
    -- Values: 'close', 'adj_close', 'volume'
    field_name          VARCHAR(30)     NOT NULL,

    -- Primary source value (yfinance, already in market_features)
    value_primary       NUMERIC(18, 6),

    -- Secondary source value (AlphaVantage)
    value_secondary     NUMERIC(18, 6),

    -- Percentage difference: (secondary - primary) / primary * 100
    -- NULL when either value is NULL
    pct_diff            NUMERIC(10, 6),

    -- Threshold used for this field at validation time (from settings.yaml)
    threshold_pct       NUMERIC(8, 4)   NOT NULL,

    -- Field-level status
    status              VARCHAR(20)     NOT NULL,

    -- AlphaVantage API response metadata
    -- Compact identifier for the AlphaVantage endpoint used.
    -- 'daily_adj' = TIME_SERIES_DAILY_ADJUSTED.
    -- VARCHAR(50) leaves room for future endpoint identifiers.
    av_api_version      VARCHAR(50),
    validated_at        TIMESTAMPTZ     NOT NULL DEFAULT NOW(),

    -- Optional notes (e.g. "known dividend adjustment difference", "split date")
    notes               TEXT,

    CONSTRAINT csv_ticker_date_field_uk UNIQUE (ticker, date, field_name),
    CONSTRAINT csv_status_ck CHECK (
        status IN (
            'ok',
            'warning',
            'discrepancy',
            'missing_in_secondary',
            'missing_in_primary',
            'error',
            'undefined_ratio'  -- primary == 0 (e.g. volume on trading halt);
                               -- mathematically undefined, not an API error
        )
    )
);

CREATE INDEX IF NOT EXISTS idx_csv_ticker_date
    ON cross_source_validation (ticker, date DESC);

CREATE INDEX IF NOT EXISTS idx_csv_status
    ON cross_source_validation (status, ticker, date DESC)
    WHERE status IN ('warning', 'discrepancy');


-- ─── View: validation_summary ─────────────────────────────────────────────────
-- Quick overview of data quality by ticker and status.
-- Usage: SELECT * FROM validation_summary;
CREATE OR REPLACE VIEW validation_summary AS
SELECT
    ticker,
    data_quality,
    COUNT(*)                                        AS row_count,
    MIN(date)                                       AS earliest_date,
    MAX(date)                                       AS latest_date,
    MAX(validated_at)                               AS last_validated_at
FROM market_features
GROUP BY ticker, data_quality
ORDER BY ticker, data_quality;


-- ─── View: discrepancies_detail ───────────────────────────────────────────────
-- All discrepancies and warnings with full context, newest first.
-- Usage: SELECT * FROM discrepancies_detail LIMIT 20;
CREATE OR REPLACE VIEW discrepancies_detail AS
SELECT
    csv.ticker,
    csv.date,
    csv.field_name,
    csv.value_primary,
    csv.value_secondary,
    ROUND(csv.pct_diff, 4)                          AS pct_diff,
    csv.threshold_pct,
    csv.status,
    csv.notes,
    csv.validated_at
FROM cross_source_validation csv
WHERE csv.status IN ('warning', 'discrepancy')
ORDER BY csv.validated_at DESC, csv.ticker, csv.date DESC, csv.field_name;
