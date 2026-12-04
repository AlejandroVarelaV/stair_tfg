-- ─────────────────────────────────────────────────────────────────────────────
-- 037_optuna_jobs_owner.sql
-- /optimize pasa de identificarse por session_id (UUID de frontend, anonimo)
-- a identificarse por owner_user_id (FK a users). Esta migracion solo
-- prepara el esquema: no toca codigo Python ni backfillea filas.
--
-- owner_user_id NULL      = job anonimo previo al sistema de usuarios (las
--                            filas existentes quedan NULL, sin migrarse).
-- owner_user_id = user.id = job lanzado por ese usuario autenticado.
--
-- session_id se deja en NULL-able y NO se elimina: las filas historicas la
-- necesitan y la baja de NOT NULL es reversible. La columna queda deprecada
-- (dejara de escribirse) pero su limpieza/DROP es tarea posterior, no esta.
-- ─────────────────────────────────────────────────────────────────────────────
BEGIN;

ALTER TABLE public.optuna_jobs
    ADD COLUMN IF NOT EXISTS owner_user_id BIGINT NULL REFERENCES users(id) ON DELETE CASCADE;

ALTER TABLE public.optuna_jobs
    ALTER COLUMN session_id DROP NOT NULL;

-- Rate limit por usuario: WHERE owner_user_id = :uid AND status IN ('pending','running').
CREATE INDEX IF NOT EXISTS idx_optuna_jobs_owner_status
    ON public.optuna_jobs (owner_user_id, status);

COMMENT ON COLUMN public.optuna_jobs.owner_user_id IS
    'Dueno del job de optimizacion. NULL para jobs anonimos previos al '
    'sistema de usuarios (no se migran). Las filas nuevas siempre lo llevaran.';

COMMENT ON COLUMN public.optuna_jobs.session_id IS
    'DEPRECADO: identidad anonima por UUID de sesion de frontend, previa a '
    'owner_user_id. Ya no se escribe en filas nuevas. Se conserva sin '
    'eliminar por las filas historicas; NOT NULL levantado en 037.';

COMMIT;

-- =============================================================================
-- ROLLBACK
-- =============================================================================
-- BEGIN;
-- DROP INDEX IF EXISTS public.idx_optuna_jobs_owner_status;
-- ALTER TABLE public.optuna_jobs ALTER COLUMN session_id SET NOT NULL;
-- ALTER TABLE public.optuna_jobs DROP COLUMN IF EXISTS owner_user_id;
-- COMMIT;
