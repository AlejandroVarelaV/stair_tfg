-- Migration 015: fix SMALLINT columns that receive Python float values
--
-- Problem: target_direction and news_article_count are SMALLINT, but the
-- Python pipeline produces float64 (0.0, 1.0, NaN) for target_direction
-- and potentially large counts for news_article_count.  psycopg2 sends
-- Python float as float8; PostgreSQL rejects float8 → int2 assignment for
-- NaN / out-of-range values with NumericValueOutOfRange.
--
-- Fix: widen both columns to DOUBLE PRECISION, consistent with every other
-- derived feature column in market_features.  No data loss — widening cast.

BEGIN;

ALTER TABLE public.market_features
    ALTER COLUMN target_direction   TYPE DOUBLE PRECISION
        USING target_direction::DOUBLE PRECISION,
    ALTER COLUMN news_article_count TYPE DOUBLE PRECISION
        USING news_article_count::DOUBLE PRECISION;

COMMENT ON COLUMN public.market_features.target_direction IS
    'Binary classification target: 1.0 if next-day log_return > 0, else 0.0. '
    'NULL for the most recent row (future return unknown). '
    'DOUBLE PRECISION to match pipeline float64 dtype (avoids psycopg2 cast error).';

COMMENT ON COLUMN public.market_features.news_article_count IS
    'Number of news articles used for news_sentiment_score on this date. '
    'DOUBLE PRECISION for dtype consistency with other feature columns.';

COMMIT;
