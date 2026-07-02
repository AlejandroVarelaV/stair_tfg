-- ─────────────────────────────────────────────────────────────────────────────
-- Migration 005 — Add technical indicator columns to market_features
--
-- Adds 16 new feature columns for momentum, trend, and volatility regime
-- signals computed by data_pipeline/tasks/features.py (Step 5).
--
-- Safe to re-run: all statements use ADD COLUMN IF NOT EXISTS.
-- No data is destroyed; existing rows get NULL for the new columns.
-- Run the daily pipeline or a backfill script to populate historical values.
--
-- Apply with:
--   psql "$DATABASE_URL" -f database/migrations/005_technical_features.sql
-- ─────────────────────────────────────────────────────────────────────────────

BEGIN;

-- ─── Momentum aliases (calendar-friendly names) ───────────────────────────
ALTER TABLE market_features ADD COLUMN IF NOT EXISTS mom_1m          DOUBLE PRECISION DEFAULT NULL;
ALTER TABLE market_features ADD COLUMN IF NOT EXISTS mom_3m          DOUBLE PRECISION DEFAULT NULL;
ALTER TABLE market_features ADD COLUMN IF NOT EXISTS mom_6m          DOUBLE PRECISION DEFAULT NULL;
ALTER TABLE market_features ADD COLUMN IF NOT EXISTS mom_12m         DOUBLE PRECISION DEFAULT NULL;

-- mom_accel = mom_3m - mom_12m
ALTER TABLE market_features ADD COLUMN IF NOT EXISTS mom_accel       DOUBLE PRECISION DEFAULT NULL;

-- ─── Trend / oscillator indicators ───────────────────────────────────────
-- (EMA12 - EMA26) / adj_close, dimensionless
ALTER TABLE market_features ADD COLUMN IF NOT EXISTS macd_histogram  DOUBLE PRECISION DEFAULT NULL;

-- Wilder's RSI, 14-period, range [0, 100]
ALTER TABLE market_features ADD COLUMN IF NOT EXISTS rsi_14          DOUBLE PRECISION DEFAULT NULL;

-- 1.0 if adj_close > SMA(200), else 0.0
ALTER TABLE market_features ADD COLUMN IF NOT EXISTS is_bull_regime  DOUBLE PRECISION DEFAULT NULL;

-- (adj_close - SMAn) / SMAn
ALTER TABLE market_features ADD COLUMN IF NOT EXISTS dist_sma50      DOUBLE PRECISION DEFAULT NULL;
ALTER TABLE market_features ADD COLUMN IF NOT EXISTS dist_sma200     DOUBLE PRECISION DEFAULT NULL;

-- (adj_close - max_252d) / max_252d, always <= 0
ALTER TABLE market_features ADD COLUMN IF NOT EXISTS dist_to_rolling_high   DOUBLE PRECISION DEFAULT NULL;

-- rolling_min_63d / rolling_max_63d - 1, always <= 0
ALTER TABLE market_features ADD COLUMN IF NOT EXISTS rolling_drawdown_3m    DOUBLE PRECISION DEFAULT NULL;

-- Bollinger Bands position, clipped to [0, 1]
ALTER TABLE market_features ADD COLUMN IF NOT EXISTS bb_position     DOUBLE PRECISION DEFAULT NULL;

-- ─── Volatility regime ────────────────────────────────────────────────────
-- z-score of vol_21d against its 252-day rolling statistics
ALTER TABLE market_features ADD COLUMN IF NOT EXISTS vol_zscore      DOUBLE PRECISION DEFAULT NULL;

-- vol_21d / 126-day rolling mean of vol_21d
ALTER TABLE market_features ADD COLUMN IF NOT EXISTS vol_ratio_6m    DOUBLE PRECISION DEFAULT NULL;

-- pct_change of vol_21d over 21 trading days
ALTER TABLE market_features ADD COLUMN IF NOT EXISTS vol_change_21d  DOUBLE PRECISION DEFAULT NULL;

COMMIT;
