-- ─────────────────────────────────────────────────────────────────────────────
-- 010_hpo.sql — HPO best hyperparameters column.
--
-- Stores the best hyperparameters found by Optuna (TAREA 3) as a JSONB
-- document in model_runs. NULL for runs where use_hpo=False.
-- ─────────────────────────────────────────────────────────────────────────────

BEGIN;

ALTER TABLE model_runs
    ADD COLUMN IF NOT EXISTS best_hyperparams JSONB;

COMMIT;
