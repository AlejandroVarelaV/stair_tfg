-- ─────────────────────────────────────────────────────────────────────────────
-- 034_model_artifacts.sql
-- Persiste el modelo entrenado (payload joblib serializado) en BD, como
-- fuente de verdad accesible desde el droplet de producción (que no tiene
-- el disco del worker donde train_and_evaluate() escribe el .pkl).
--
-- Tabla APARTE (no columna en model_runs) para no arrastrar blobs bytea en
-- los SELECTs de listado de model_runs (tabla de performance, etc).
--
-- UNIQUE en model_run_id: un artifact por modelo. ON DELETE CASCADE: si se
-- borra el model_run, su artifact deja de tener sentido.
-- ─────────────────────────────────────────────────────────────────────────────
BEGIN;

CREATE TABLE IF NOT EXISTS public.model_artifacts (
    id            BIGSERIAL PRIMARY KEY,
    model_run_id  BIGINT NOT NULL UNIQUE REFERENCES model_runs(id) ON DELETE CASCADE,
    artifact      BYTEA NOT NULL,
    size_bytes    BIGINT NOT NULL,
    created_at    TIMESTAMPTZ NOT NULL DEFAULT now()
);

COMMIT;
