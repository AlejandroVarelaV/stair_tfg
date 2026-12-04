-- ─────────────────────────────────────────────────────────────────────────────
-- 032_jobs.sql
-- Cola de jobs FIFO generica, enlazada a users. Claim atomico via
-- FOR UPDATE SKIP LOCKED (ver api/jobs/queue.py::claim_next).
--
-- NO sustituye optuna_jobs (esa tabla sigue sirviendo /optimize sin cambios).
-- Esta tabla es infraestructura nueva para Fase 3 (conectar /optimize y
-- /retrain a la cola); en esta fase solo se prueba la mecanica con handlers
-- dummy (ver scripts/run_job_worker.py).
--
-- Estados posibles:
--   queued    → encolado, esperando a que un worker lo reclame
--   running   → un worker lo reclamo y lo esta ejecutando
--   done      → completado con exito
--   failed    → el handler lanzo una excepcion
--   cancelled → cancelado (no usado todavia en esta fase, reservado)
-- ─────────────────────────────────────────────────────────────────────────────
BEGIN;

CREATE TABLE IF NOT EXISTS public.jobs (
    id            BIGSERIAL     PRIMARY KEY,
    owner_user_id BIGINT        NOT NULL REFERENCES users(id) ON DELETE CASCADE,
    kind          TEXT          NOT NULL CHECK (kind IN ('optimize','retrain')),
    status        TEXT          NOT NULL DEFAULT 'queued'
                      CHECK (status IN ('queued','running','done','failed','cancelled')),
    params        JSONB         NOT NULL DEFAULT '{}'::jsonb,
    result        JSONB,
    error_message TEXT,
    worker_id     TEXT,
    heartbeat_at  TIMESTAMPTZ,
    created_at    TIMESTAMPTZ   NOT NULL DEFAULT now(),
    started_at    TIMESTAMPTZ,
    finished_at   TIMESTAMPTZ
);

-- Claim FIFO: WHERE status='queued' ORDER BY created_at FOR UPDATE SKIP LOCKED
CREATE INDEX IF NOT EXISTS idx_jobs_status_created
    ON public.jobs (status, created_at);

-- Listado de jobs de un usuario, mas recientes primero
CREATE INDEX IF NOT EXISTS idx_jobs_owner_created
    ON public.jobs (owner_user_id, created_at DESC);

COMMIT;
