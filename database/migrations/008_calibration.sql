-- ─────────────────────────────────────────────────────────────────────────────
-- Migration 008 — Platt Scaling calibration metrics
--
-- Adds two columns to model_runs for tracking Brier score improvement
-- produced by isotonic regression calibration on classifiers.
--
-- brier_score_raw:        Brier score on the calibration holdout (20% of
--                         training data) BEFORE calibration is applied.
-- brier_score_calibrated: Brier score on the same holdout AFTER isotonic
--                         calibration. Should be ≤ brier_score_raw.
--
-- Both columns are NULL for regression models (calibration not applicable).
-- ─────────────────────────────────────────────────────────────────────────────

BEGIN;

ALTER TABLE model_runs
    ADD COLUMN IF NOT EXISTS oos_brier_score_raw        NUMERIC(8, 6),
    ADD COLUMN IF NOT EXISTS oos_brier_score_calibrated NUMERIC(8, 6);

COMMIT;
