-- ─────────────────────────────────────────────────────────────────────────────
-- 035_run_tag_manual.sql
-- Extiende model_runs.run_tag para admitir 'manual' — retrain CASO A de la
-- cola (jobs.kind='retrain', params={hyperparams, model_name, ...} SIN
-- optimize_job_id): el usuario elige los hiperparámetros a mano, sin pasar
-- por Optuna antes. optuna_dsr queda NULL (no aplica) y
-- source_optimize_job_id también queda NULL (no hay optimize del que
-- heredar). run_tag='manual' es la marca positiva que permite a la UI
-- distinguir "sin optimización" de un run público legado (run_tag NULL)
-- o del caso B (run_tag='default', ver 033_model_runs_owner.sql).
--
-- No afecta las filas existentes: 'hpo'/'default'/NULL siguen válidos,
-- solo se añade 'manual' al CHECK (026_run_tag_deployed.sql).
-- ─────────────────────────────────────────────────────────────────────────────
BEGIN;

ALTER TABLE public.model_runs
    DROP CONSTRAINT model_runs_run_tag_valid;

ALTER TABLE public.model_runs
    ADD CONSTRAINT model_runs_run_tag_valid
        CHECK (run_tag IS NULL OR run_tag IN ('hpo', 'default', 'manual'));

COMMENT ON COLUMN public.model_runs.run_tag IS
    '''hpo'' | ''default'' | ''manual'' | NULL (legacy pre-026). '
    '''manual'' (035): retrain caso A — hiperparámetros elegidos a mano, '
    'sin Optuna previo (optuna_dsr NULL, source_optimize_job_id NULL). '
    '''hpo''/''default'': doble run comparativo del retraining masivo. '
    'NULL = run anterior a 026 (tratado como default a efectos de la API).';

COMMIT;

-- =============================================================================
-- ROLLBACK
-- =============================================================================
-- BEGIN;
-- ALTER TABLE public.model_runs DROP CONSTRAINT model_runs_run_tag_valid;
-- ALTER TABLE public.model_runs ADD CONSTRAINT model_runs_run_tag_valid
--     CHECK (run_tag IS NULL OR run_tag IN ('hpo', 'default'));
-- COMMENT ON COLUMN public.model_runs.run_tag IS
--     '''hpo'' | ''default'' | NULL (legacy pre-026). '
--     'Distingue los dos runs del doble experimento comparativo. '
--     'NULL = run anterior a esta migración (tratado como default a efectos de la API).';
-- COMMIT;
