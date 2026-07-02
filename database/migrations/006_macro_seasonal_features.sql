-- ─────────────────────────────────────────────────────────────────────────────
-- Migration 006 — Add macro-economic, VIX-derived, and seasonal feature columns
--
-- Adds 15 new feature columns across three groups:
--   PARTE A (5): VIX-derived signals
--   PARTE B (5): Macro-economic signals (FEDFUNDS, TLT, GLD)
--   PARTE C (5): Seasonal / calendar signals
--
-- Safe to re-run: all statements use ADD COLUMN IF NOT EXISTS.
-- Existing rows receive NULL for the new columns.
-- Run the daily pipeline or a backfill script to populate historical values.
--
-- Apply with:
--   psql "$DATABASE_URL" -f database/migrations/006_macro_seasonal_features.sql
-- ─────────────────────────────────────────────────────────────────────────────

BEGIN;

-- ─── PARTE A: VIX-derived features ───────────────────────────────────────────
-- Source: FRED VIXCLS via sentiment pipeline + macro_features.compute_vix_features

-- Raw VIX close (alias of vix_close stored separately for ML feature clarity)
ALTER TABLE market_features ADD COLUMN IF NOT EXISTS vix_level       DOUBLE PRECISION DEFAULT NULL;

-- Binary regime flags: 1.0 if VIX > threshold, else 0.0
ALTER TABLE market_features ADD COLUMN IF NOT EXISTS vix_above_20    DOUBLE PRECISION DEFAULT NULL;
ALTER TABLE market_features ADD COLUMN IF NOT EXISTS vix_above_30    DOUBLE PRECISION DEFAULT NULL;

-- VIX / rolling_mean_126d(VIX): > 1 means current fear is above 6-month average
ALTER TABLE market_features ADD COLUMN IF NOT EXISTS vix_ratio_6m    DOUBLE PRECISION DEFAULT NULL;

-- pct_change of VIX over 21 trading days
ALTER TABLE market_features ADD COLUMN IF NOT EXISTS vix_change_21d  DOUBLE PRECISION DEFAULT NULL;

-- ─── PARTE B: Macro-economic features ────────────────────────────────────────
-- Source: FRED FEDFUNDS (monthly → daily ffill), Yahoo Finance TLT / GLD

-- Effective Federal Funds Rate (%), forward-filled from monthly FRED observations
ALTER TABLE market_features ADD COLUMN IF NOT EXISTS fed_funds_rate          DOUBLE PRECISION DEFAULT NULL;

-- fed_funds_rate(t) − fed_funds_rate(t−21) in percentage points
ALTER TABLE market_features ADD COLUMN IF NOT EXISTS fed_funds_change_21d    DOUBLE PRECISION DEFAULT NULL;

-- 1.0 if fed_funds_rate > fed_funds_rate 63 trading days ago (raising cycle)
ALTER TABLE market_features ADD COLUMN IF NOT EXISTS fed_raising_cycle       DOUBLE PRECISION DEFAULT NULL;

-- 21-day price return of TLT (iShares 20+ Year Treasury Bond ETF)
ALTER TABLE market_features ADD COLUMN IF NOT EXISTS tlt_return_21d          DOUBLE PRECISION DEFAULT NULL;

-- GLD close price z-scored over 252-day rolling window
ALTER TABLE market_features ADD COLUMN IF NOT EXISTS gld_close_norm          DOUBLE PRECISION DEFAULT NULL;

-- ─── PARTE C: Seasonal / calendar features ────────────────────────────────────
-- Computed from date column; always non-null after backfill

-- January Effect anomaly flag
ALTER TABLE market_features ADD COLUMN IF NOT EXISTS is_january              DOUBLE PRECISION DEFAULT NULL;

-- Santa rally / tax-loss selling flag
ALTER TABLE market_features ADD COLUMN IF NOT EXISTS is_december             DOUBLE PRECISION DEFAULT NULL;

-- "Sell in May and go away" half-year window (May through October inclusive)
ALTER TABLE market_features ADD COLUMN IF NOT EXISTS is_may_to_october       DOUBLE PRECISION DEFAULT NULL;

-- Calendar month number [1..12] stored as float for ML compatibility
ALTER TABLE market_features ADD COLUMN IF NOT EXISTS month_of_year           DOUBLE PRECISION DEFAULT NULL;

-- 1.0 if the previous trading day's return was negative (short-term reversal signal)
ALTER TABLE market_features ADD COLUMN IF NOT EXISTS prev_day_was_down       DOUBLE PRECISION DEFAULT NULL;

COMMIT;
