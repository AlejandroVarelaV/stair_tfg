-- migration 020_create_optuna_jobs.sql
-- Tabla de jobs de optimización Optuna lanzados desde el frontend.
--
-- Persiste el estado de cada job para que:
--   - El frontend pueda hacer polling (GET /optimize/{job_id}/status).
--   - El rate limiting funcione entre reinicios de la API.
--   - Los jobs puedan cancelarse desde el frontend (DELETE /optimize/{job_id}).
--
-- Estados posibles:
--   pending   → job creado, esperando slot en el ThreadPoolExecutor
--   running   → trial loop activo
--   done      → completado con éxito
--   failed    → error durante la optimización
--   timeout   → superó study_timeout_minutes; reporta best_sharpe hasta ese momento
--   cancelled → cancelado por el usuario vía DELETE

CREATE TABLE IF NOT EXISTS public.optuna_jobs (
    job_id               UUID         PRIMARY KEY DEFAULT gen_random_uuid(),
    session_id           VARCHAR(64)  NOT NULL,
    model_name           VARCHAR(50)  NOT NULL,
    granularity          VARCHAR(20)  NOT NULL,
    horizon              INTEGER      NOT NULL,
    task_type            VARCHAR(20)  NOT NULL,
    status               VARCHAR(20)  NOT NULL DEFAULT 'pending'
                             CHECK (status IN ('pending','running','done','failed','timeout','cancelled')),
    n_trials_total       INTEGER,
    n_trials_done        INTEGER      NOT NULL DEFAULT 0,
    best_sharpe          NUMERIC(10,6),
    started_at           TIMESTAMPTZ  NOT NULL DEFAULT NOW(),
    finished_at          TIMESTAMPTZ,
    error_message        TEXT,
    estimated_remaining_sec  INTEGER,
    cancel_requested     BOOLEAN      NOT NULL DEFAULT FALSE
);

-- Índice para el rate limiting por sesión (busca jobs activos de una sesión)
CREATE INDEX IF NOT EXISTS idx_optuna_jobs_session_status
    ON optuna_jobs(session_id, status);

-- Índice para el rate limiting global (cuenta jobs activos en total)
CREATE INDEX IF NOT EXISTS idx_optuna_jobs_status_started
    ON optuna_jobs(status, started_at);

COMMENT ON TABLE public.optuna_jobs IS
    'Jobs de optimización de hiperparámetros Optuna. '
    'Estado gestionado por api/routers/optimization.py via ThreadPoolExecutor. '
    'Creado en migración 020 (Prompt D).';

COMMENT ON COLUMN public.optuna_jobs.cancel_requested IS
    'Flag leído por el thread de optimización para cancelación cooperativa.';
COMMENT ON COLUMN public.optuna_jobs.best_sharpe IS
    'Mejor Sharpe OOS encontrado hasta el momento (actualizado tras cada trial).';
COMMENT ON COLUMN public.optuna_jobs.estimated_remaining_sec IS
    'Segundos estimados hasta completar todos los trials. '
    'Calculado como (n_trials_total - n_trials_done) * avg_trial_seconds.';
