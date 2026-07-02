-- ─────────────────────────────────────────────────────────────────────────────
-- 002_adj_close_v2.sql — Schema v2: store corporate action factors.
--
-- MOTIVATION:
--   yfinance computes adj_close retroactively: after any dividend or split,
--   ALL historical adj_close values change. Storing adj_close directly means
--   the DB becomes stale after every corporate event. v2 stores the raw
--   close price and the per-day corporate action factors, so features.py
--   can recompute adj_close from immutable inputs at any time.
--
-- WHAT THIS ADDS:
--   dividend_amount   : Cash dividend on ex-date (0.0 when no event).
--   split_coefficient : Split ratio on effective date (1.0 when no event).
--                       yfinance convention: 2.0 for a 2-for-1 split.
--
-- adj_close is KEPT for backward compatibility. It is now computed by
-- features._compute_adj_close_series() rather than taken from yfinance.
--
-- AFTER APPLYING THIS MIGRATION, run:
--   python scripts/backfill_adj_close_v2.py
-- This backfill populates div/split for ALL existing rows using yfinance
-- (~5s for SPY). Without it, the first recalculation after a corporate event
-- will use defaults (0/1), giving adj_close = close for historical rows.
--
-- Run once:
--   psql -d market_data -f database/migrations/002_adj_close_v2.sql
-- ─────────────────────────────────────────────────────────────────────────────

ALTER TABLE market_features
    ADD COLUMN IF NOT EXISTS dividend_amount   NUMERIC(12, 6) NOT NULL DEFAULT 0,
    ADD COLUMN IF NOT EXISTS split_coefficient NUMERIC(10, 6) NOT NULL DEFAULT 1;

ALTER TABLE market_features
    DROP CONSTRAINT IF EXISTS market_features_split_coeff_pos;
ALTER TABLE market_features
    ADD CONSTRAINT market_features_split_coeff_pos
    CHECK (split_coefficient > 0);

ALTER TABLE market_features
    DROP CONSTRAINT IF EXISTS market_features_dividend_nonneg;
ALTER TABLE market_features
    ADD CONSTRAINT market_features_dividend_nonneg
    CHECK (dividend_amount >= 0);

CREATE INDEX IF NOT EXISTS idx_mf_corporate_actions
    ON market_features (ticker, date)
    WHERE dividend_amount > 0 OR split_coefficient != 1;

COMMENT ON COLUMN market_features.dividend_amount IS
    'Cash dividend per share on ex-date. 0.0 on non-event days. '
    'Source: yfinance Ticker.dividends.';

COMMENT ON COLUMN market_features.split_coefficient IS
    'Split ratio on effective date. 1.0 on non-event days. '
    '2.0 for a 2-for-1 split (yfinance: new/old). '
    'Source: yfinance Ticker.splits.';
