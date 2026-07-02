-- ─────────────────────────────────────────────────────────────────────────────
-- Migration 007 — Binary classification target + extended model_runs metrics
--
-- Changes:
--   market_features:
--     target_direction SMALLINT  — pre-computed classification target.
--       1 if log_return[t+1] > 0, else 0.  NULL for the last row (no t+1).
--       Stored for ML use ONLY; never use as a feature (lookahead bias).
--
--   model_runs:
--     oos_accuracy     NUMERIC(6,4)  — OOS accuracy (classification)
--     oos_f1           NUMERIC(6,4)  — OOS F1-score binary (classification)
--     oos_roc_auc      NUMERIC(6,4)  — OOS ROC-AUC (classification)
--     oos_brier_score  NUMERIC(8,6)  — OOS Brier score (classification, lower=better)
--     oos_mcc          NUMERIC(6,4)  — OOS Matthews Correlation Coefficient [-1,1]
--
-- Safe to re-run: all statements use ADD COLUMN IF NOT EXISTS.
--
-- Apply with:
--   psql "$DATABASE_URL" -f database/migrations/007_classification.sql
-- ─────────────────────────────────────────────────────────────────────────────

BEGIN;

-- ─── market_features: classification target ──────────────────────────────────

ALTER TABLE market_features
    ADD COLUMN IF NOT EXISTS target_direction SMALLINT DEFAULT NULL;

COMMENT ON COLUMN market_features.target_direction IS
    '1 if log_return[t+1] > 0, else 0.  NULL for the most recent row. '
    'Use as ML classification target ONLY — never as an input feature.';

-- ─── model_runs: extended classification metrics ──────────────────────────────

ALTER TABLE model_runs ADD COLUMN IF NOT EXISTS oos_accuracy    NUMERIC(6, 4);
ALTER TABLE model_runs ADD COLUMN IF NOT EXISTS oos_f1          NUMERIC(6, 4);
ALTER TABLE model_runs ADD COLUMN IF NOT EXISTS oos_roc_auc     NUMERIC(6, 4);
ALTER TABLE model_runs ADD COLUMN IF NOT EXISTS oos_brier_score NUMERIC(8, 6);
ALTER TABLE model_runs ADD COLUMN IF NOT EXISTS oos_mcc         NUMERIC(6, 4);

COMMENT ON COLUMN model_runs.oos_accuracy    IS 'OOS accuracy (classification). NULL for regression models.';
COMMENT ON COLUMN model_runs.oos_f1          IS 'OOS F1-score binary average (classification). NULL for regression.';
COMMENT ON COLUMN model_runs.oos_roc_auc     IS 'OOS ROC-AUC (classification). NULL for regression.';
COMMENT ON COLUMN model_runs.oos_brier_score IS 'OOS Brier score (classification, lower=better). NULL for regression.';
COMMENT ON COLUMN model_runs.oos_mcc         IS 'OOS Matthews Correlation Coefficient [-1,1] (classification). NULL for regression.';

COMMIT;
