-- ─────────────────────────────────────────────────────────────────────────────
-- 031_users.sql
-- Tabla de usuarios para autenticacion propia (JWT). Fase 1: solo login/registro,
-- sin FKs hacia optuna_jobs ni model_runs (eso es Fase 2).
-- ─────────────────────────────────────────────────────────────────────────────
BEGIN;

CREATE EXTENSION IF NOT EXISTS citext;

CREATE TABLE IF NOT EXISTS public.users (
    id            BIGSERIAL     PRIMARY KEY,
    email         CITEXT        UNIQUE NOT NULL,
    password_hash TEXT          NOT NULL,
    is_active     BOOLEAN       NOT NULL DEFAULT true,
    is_verified   BOOLEAN       NOT NULL DEFAULT false,
    created_at    TIMESTAMPTZ   NOT NULL DEFAULT now()
);

-- La restriccion UNIQUE de arriba ya crea un indice btree sobre email;
-- no se anade uno adicional para evitar duplicidad.

COMMIT;
