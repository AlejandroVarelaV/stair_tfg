-- ─────────────────────────────────────────────────────────────────────────────
-- 039_jobs_cancel_requested.sql
-- El worker (scripts/run_job_worker.py) YA comprueba cancel_requested en la
-- fila del job para abortar un retrain en curso, pero public.jobs no tiene
-- esa columna todavia. optuna_jobs ya la tiene (mismo patron: boolean not
-- null default false); esta migracion replica ese precedente en jobs.
--
-- El CHECK de status (jobs_status_check) ya permite 'cancelled' desde la
-- creacion de la tabla, asi que no se toca aqui.
--
-- Las filas existentes quedan en false: nada se cancela retroactivamente.
-- No se anade indice: la columna se consulta junto al claim del job por id
-- (lookup por PK), no hay barrido por cancel_requested.
-- ─────────────────────────────────────────────────────────────────────────────
BEGIN;

ALTER TABLE public.jobs
    ADD COLUMN IF NOT EXISTS cancel_requested BOOLEAN NOT NULL DEFAULT false;

COMMENT ON COLUMN public.jobs.cancel_requested IS
    'El worker la lee mientras procesa el job para abortar un retrain en '
    'curso. La activa el endpoint de cancelacion (con ownership del '
    'usuario autenticado), nunca el worker mismo.';

COMMIT;

-- =============================================================================
-- ROLLBACK
-- =============================================================================
-- BEGIN;
-- ALTER TABLE public.jobs DROP COLUMN IF EXISTS cancel_requested;
-- COMMIT;
