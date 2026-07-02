-- =============================================================================
-- Migración 023: Frente D Fase 1 — capa de métricas completa
-- =============================================================================
-- Añade columnas nullable a model_runs y model_performance_by_period.
-- Filas existentes quedan con NULL y se poblarán en el próximo retrain.
-- Backward-compat: .pkl existentes y runs anteriores siguen funcionando.
--
-- Columnas nuevas en model_runs:
--   oos_sharpe          — Sharpe OOS promedio (era embebido en dict, ahora explícito)
--   oos_recall_bearish  — recall clase 0 (bajista), métrica de riesgo/crisis
--
-- Columnas nuevas en model_performance_by_period:
--   sharpe      — Sharpe de estrategia para ese régimen (reg. OOS)
--   sortino     — Sortino de estrategia para ese régimen
--   mdd         — Max Drawdown de estrategia en ese régimen [0, 1]
--   down_capture — Captura en períodos bajistas vs benchmark
-- =============================================================================

BEGIN;

-- -----------------------------------------------------------------------------
-- model_runs — nuevas columnas
-- -----------------------------------------------------------------------------

ALTER TABLE model_runs
    ADD COLUMN IF NOT EXISTS oos_sharpe         DOUBLE PRECISION,
    ADD COLUMN IF NOT EXISTS oos_recall_bearish NUMERIC(6, 4)
        CONSTRAINT model_runs_recall_bearish_range
            CHECK (oos_recall_bearish IS NULL
                   OR (oos_recall_bearish >= 0 AND oos_recall_bearish <= 1));

COMMENT ON COLUMN model_runs.oos_sharpe IS
    'Sharpe ratio OOS medio del walk-forward. '
    'Antes embebido en el dict de métricas fold; ahora columna explícita. '
    'NULL para modelos entrenados antes de Frente D Fase 1.';

COMMENT ON COLUMN model_runs.oos_recall_bearish IS
    'Recall de la clase bajista (pos_label=0) en clasificación. '
    'Métrica de riesgo: fracción de días de caída detectados por el modelo. '
    'NULL para modelos de regresión.';

-- -----------------------------------------------------------------------------
-- model_performance_by_period — nuevas columnas económicas por régimen
-- -----------------------------------------------------------------------------

ALTER TABLE model_performance_by_period
    ADD COLUMN IF NOT EXISTS sharpe       DOUBLE PRECISION,
    ADD COLUMN IF NOT EXISTS sortino      DOUBLE PRECISION,
    ADD COLUMN IF NOT EXISTS mdd          DOUBLE PRECISION
        CONSTRAINT mpbp_mdd_range
            CHECK (mdd IS NULL OR (mdd >= 0 AND mdd <= 1)),
    ADD COLUMN IF NOT EXISTS down_capture DOUBLE PRECISION;

COMMENT ON COLUMN model_performance_by_period.sharpe IS
    'Sharpe anualizado de la estrategia (sign(pred)×return) en este régimen. '
    'NULL para clasificadores (y_returns no disponible) y períodos con <5 obs.';

COMMENT ON COLUMN model_performance_by_period.sortino IS
    'Sortino anualizado de la estrategia en este régimen. '
    'Downside std usa MAR=0 sobre todos los períodos.';

COMMENT ON COLUMN model_performance_by_period.mdd IS
    'Maximum Drawdown de la estrategia en este régimen [0,1]. '
    'Calculado sobre la curva de equity acumulada de los retornos OOS.';

COMMENT ON COLUMN model_performance_by_period.down_capture IS
    'Down-capture ratio: pérdida media de estrategia / pérdida media de mercado '
    'en períodos bajistas. <1 = estrategia pierde menos que el mercado.';

COMMIT;

-- =============================================================================
-- ROLLBACK
-- =============================================================================
-- ALTER TABLE model_performance_by_period
--     DROP COLUMN IF EXISTS sharpe,
--     DROP COLUMN IF EXISTS sortino,
--     DROP COLUMN IF EXISTS mdd,
--     DROP COLUMN IF EXISTS down_capture;
-- ALTER TABLE model_runs
--     DROP COLUMN IF EXISTS oos_sharpe,
--     DROP COLUMN IF EXISTS oos_recall_bearish;
