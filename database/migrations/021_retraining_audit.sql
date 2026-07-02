-- migration 021_retraining_audit.sql
-- Tabla de auditoría de reentrenamientos masivos.
--
-- Registra cada ejecución del script scripts/retrain_all_production_models.py
-- con: modelo, hiperparámetros usados, métricas OOS, si se aplicó Optuna,
-- y el git commit del código con el que se entrenó.
--
-- Permite reconstruir qué modelo, con qué datos y configuración, fue
-- desplegado en producción en cada momento. Idempotente: el script de
-- retraining puede relanzarse sin duplicar entradas del mismo día.

CREATE TABLE IF NOT EXISTS public.retraining_audit (
    id               SERIAL       PRIMARY KEY,
    triggered_at     TIMESTAMPTZ  NOT NULL DEFAULT NOW(),
    model_name       VARCHAR(50)  NOT NULL,
    granularity      VARCHAR(20)  NOT NULL,
    horizon          INTEGER      NOT NULL,
    task_type        VARCHAR(20)  NOT NULL,
    hyperparams      JSONB,
    metrics_oos      JSONB,
    optuna_study     VARCHAR(120),          -- NULL si se usaron defaults o mini-grid
    model_pkl_path   VARCHAR(255),
    git_commit       VARCHAR(40),
    notes            TEXT
);

-- Índice para queries por modelo y fecha (historial de reentrenamientos)
CREATE INDEX IF NOT EXISTS idx_retraining_audit_model_triggered
    ON retraining_audit(model_name, granularity, horizon, triggered_at DESC);

COMMENT ON TABLE public.retraining_audit IS
    'Auditoría de reentrenamientos masivos (scripts/retrain_all_production_models.py). '
    'Creado en migración 021 (Prompt D).';

COMMENT ON COLUMN public.retraining_audit.optuna_study IS
    'Nombre del estudio Optuna usado (e.g. xgboost_daily_5d_regression). '
    'NULL si el modelo usó hiperparámetros por defecto o mini-grid Ridge/Lasso.';
COMMENT ON COLUMN public.retraining_audit.git_commit IS
    'Hash del commit de git con el que se ejecutó el retraining. '
    'Permite reproducibilidad y auditoría de cambios de código.';
