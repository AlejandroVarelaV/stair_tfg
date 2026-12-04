-- ─────────────────────────────────────────────────────────────────────────────
-- 033_model_runs_owner.sql
-- Aisla model_runs por usuario para el verbo 'retrain' caso B de la cola
-- (jobs.kind='retrain'): un usuario reentrena con los best_params de un
-- optimize propio y registra un modelo PRIVADO.
--
-- owner_user_id NULL      = modelo publico (los 402 runs existentes quedan
--                            NULL sin migrarse — comportamiento preservado).
-- owner_user_id = user.id = modelo privado de ese usuario.
--
-- source_optimize_job_id referencia el job 'optimize' (tabla jobs) cuyo
-- best_params/dsr se heredaron para este entrenamiento. Se usa una FK
-- tipada en vez de una nota de texto libre porque model_runs.run_tag tiene
-- un CHECK que solo admite 'hpo'/'default'/NULL (ver 026_run_tag_deployed.sql)
-- y no hay columna de notas: la FK permite recuperar dsr/study_name/
-- sharpe_is/dsr_n_trials haciendo JOIN a jobs.result sin duplicar esos
-- datos en model_runs.
-- ─────────────────────────────────────────────────────────────────────────────
BEGIN;

ALTER TABLE public.model_runs
    ADD COLUMN IF NOT EXISTS owner_user_id BIGINT NULL REFERENCES users(id) ON DELETE CASCADE;

ALTER TABLE public.model_runs
    ADD COLUMN IF NOT EXISTS source_optimize_job_id BIGINT NULL REFERENCES jobs(id) ON DELETE SET NULL;

-- Listado de modelos privados de un usuario, mas recientes primero.
CREATE INDEX IF NOT EXISTS idx_model_runs_owner_created
    ON public.model_runs (owner_user_id, created_at DESC)
    WHERE owner_user_id IS NOT NULL;

COMMIT;
