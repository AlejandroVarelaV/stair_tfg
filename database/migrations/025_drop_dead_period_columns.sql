-- =============================================================================
-- Migración 025: Drop columnas muertas de model_performance_by_period
-- =============================================================================
-- Las columnas sharpe, sortino, mdd, down_capture fueron añadidas en la
-- migración 023 como métricas económicas por régimen (proxy económico).
-- El proxy fue descartado en Frente D Fase 2a: el cálculo requería señales
-- de retorno por período que no se alinean con la evaluación por fold OOS.
--
-- Auditoría pre-drop (2026-06-08):
--   - _save_period_metrics INSERT (training.py): no escribe ninguna de las 4
--   - api/routers/models.py SELECT: no lee ninguna de las 4
--   - frontend PeriodPerformance TypeScript: no referencia ninguna de las 4
--   - Solo aparecen en migration 023 y un comentario de docstring en training.py
--   → Cero lectores. Drop seguro.
-- =============================================================================

BEGIN;

ALTER TABLE model_performance_by_period
    DROP COLUMN IF EXISTS sharpe,
    DROP COLUMN IF EXISTS sortino,
    DROP COLUMN IF EXISTS mdd,
    DROP COLUMN IF EXISTS down_capture;

COMMIT;

-- =============================================================================
-- ROLLBACK (re-añadir como nullable; datos perdidos, no recuperables)
-- =============================================================================
-- ALTER TABLE model_performance_by_period
--     ADD COLUMN IF NOT EXISTS sharpe       DOUBLE PRECISION,
--     ADD COLUMN IF NOT EXISTS sortino      DOUBLE PRECISION,
--     ADD COLUMN IF NOT EXISTS mdd          DOUBLE PRECISION
--         CONSTRAINT mpbp_mdd_range
--             CHECK (mdd IS NULL OR (mdd >= 0 AND mdd <= 1)),
--     ADD COLUMN IF NOT EXISTS down_capture DOUBLE PRECISION;
