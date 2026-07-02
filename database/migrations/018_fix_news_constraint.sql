-- =============================================================================
-- Migration 018: Fix news_sentiment_raw uniqueness constraint
-- Project: Plataforma de Análisis Financiero
-- =============================================================================
-- Rationale: The original constraint UNIQUE(market_ticker, url) treated two
-- independent sources collecting the same article as duplicates, losing a
-- valid observation. AlphaVantage uses proprietary NLP; Finnhub uses the
-- local LM scorer — both are independent views of the same headline.
--
-- The new constraint UNIQUE(market_ticker, url, source) allows multiple rows
-- for the same URL when they come from different sources, models the data
-- honestly, and generalises for GDELT (future work) without further schema
-- changes.
-- =============================================================================

BEGIN;

-- Drop the old two-column constraint
ALTER TABLE news_sentiment_raw
    DROP CONSTRAINT IF EXISTS nsr_ticker_url_uk;

-- Add the three-column constraint
ALTER TABLE news_sentiment_raw
    ADD CONSTRAINT nsr_ticker_url_source_uk UNIQUE (market_ticker, url, source);

COMMENT ON CONSTRAINT nsr_ticker_url_source_uk ON news_sentiment_raw IS
    'Each (market_ticker, url, source) triplet is unique: the same article '
    'from two different sources produces two independent rows with independent '
    'sentiment scores.';

COMMIT;
