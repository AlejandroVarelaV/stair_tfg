-- =============================================================================
-- Migración 004: tabla model_runs
-- =============================================================================
-- Registra cada ejecución de entrenamiento de un modelo ML.
-- Llamada desde training.py (_register_model_run) tras cada train_and_evaluate()
-- y desde retrain_all() para el reentrenamiento masivo del pipeline diario.
--
-- IDENTIFICACIÓN DE UN "PUESTO DE MODELO":
--   La combinación (ticker, model_name, granularity, horizon) identifica
--   unívocamente un slot de predicción en producción.
--   Puede existir más de un registro por slot (histórico de versiones).
--   El modelo activo es el más reciente con status='ok' y mayor directional_acc.
--
-- COMPATIBILIDAD:
--   La constraint UNIQUE incluye trained_at como desempate, de modo que
--   re-ejecuciones del mismo entrenamiento en momentos distintos generan
--   registros independientes (no sobreescriben). El ON CONFLICT DO UPDATE
--   en training.py solo actúa si se ejecuta exactamente el mismo timestamp,
--   lo cual en la práctica no ocurre (timestamps al segundo son únicos).
--
-- ROLLBACK:
--   Ver sección final de este fichero.
-- =============================================================================

BEGIN;

-- -----------------------------------------------------------------------------
-- Tipo enumerado para status
-- -----------------------------------------------------------------------------
-- Usar TEXT con CHECK en lugar de un TYPE para mayor portabilidad entre
-- entornos (algunos deploys no tienen permisos para CREATE TYPE).

-- -----------------------------------------------------------------------------
-- Tabla principal
-- -----------------------------------------------------------------------------

CREATE TABLE IF NOT EXISTS model_runs (
    -- Clave primaria autoincremental
    id               BIGSERIAL       PRIMARY KEY,

    -- Identificación del slot de modelo
    ticker           VARCHAR(20)     NOT NULL,
    model_name       VARCHAR(50)     NOT NULL,
    granularity      VARCHAR(20)     NOT NULL,
    horizon          SMALLINT        NOT NULL
                         CONSTRAINT model_runs_horizon_positive
                             CHECK (horizon >= 1 AND horizon <= 252),
    task_type        VARCHAR(20)     NOT NULL
                         CONSTRAINT model_runs_task_type_valid
                             CHECK (task_type IN ('regression', 'classification')),

    -- Temporalidad del entrenamiento
    -- trained_at es el inicio del entrenamiento (capturado en train_and_evaluate),
    -- NO el momento de serialización (ver corrección M1 del informe de auditoría).
    trained_at       TIMESTAMPTZ     NOT NULL,

    -- Métricas OOS consolidadas
    directional_acc  NUMERIC(6, 4)   -- % en [0, 1], e.g. 0.5432
                         CONSTRAINT model_runs_da_range
                             CHECK (directional_acc IS NULL
                                    OR (directional_acc >= 0 AND directional_acc <= 1)),
    oos_mae          NUMERIC(10, 6),  -- Mean Absolute Error
    oos_rmse         NUMERIC(10, 6),  -- Root Mean Squared Error
    oos_r2           NUMERIC(8, 4),   -- R² (puede ser negativo)

    -- Información del entrenamiento
    n_train_samples  INTEGER,
    model_path       TEXT,            -- Ruta al fichero .pkl en disco

    -- Estado del entrenamiento
    status           VARCHAR(20)     NOT NULL DEFAULT 'ok'
                         CONSTRAINT model_runs_status_valid
                             CHECK (status IN ('ok', 'error', 'running')),
    error_msg        TEXT,           -- Rellenado cuando status='error'

    -- Auditoría de inserción (útil para debugging de pipeline)
    created_at       TIMESTAMPTZ     NOT NULL DEFAULT NOW(),

    -- Constraint de unicidad: cada entrenamiento es único por slot + timestamp.
    -- Permite múltiples versiones del mismo slot en el histórico.
    CONSTRAINT model_runs_uk
        UNIQUE (ticker, model_name, granularity, horizon, trained_at)
);

-- -----------------------------------------------------------------------------
-- Índices
-- -----------------------------------------------------------------------------

-- Índice principal: consulta del mejor modelo para un slot dado.
-- Usado por serialization.get_best_model() cuando migre de glob a SQL.
-- Query patrón:
--   SELECT * FROM model_runs
--   WHERE ticker = $1 AND model_name = $2
--     AND granularity = $3 AND horizon = $4 AND status = 'ok'
--   ORDER BY directional_acc DESC, trained_at DESC
--   LIMIT 1;
CREATE INDEX IF NOT EXISTS idx_model_runs_slot_performance
    ON model_runs (ticker, model_name, granularity, horizon, status, directional_acc DESC, trained_at DESC);

-- Índice para listar todos los modelos de un ticker (panel de comparativa).
-- Usado por GET /api/v1/models/performance.
CREATE INDEX IF NOT EXISTS idx_model_runs_ticker_granularity
    ON model_runs (ticker, granularity, horizon, status);

-- Índice temporal para auditoría y limpieza de modelos obsoletos.
CREATE INDEX IF NOT EXISTS idx_model_runs_trained_at
    ON model_runs (trained_at DESC);

-- -----------------------------------------------------------------------------
-- Comentarios de columna (documentación inline en el schema de DB)
-- -----------------------------------------------------------------------------

COMMENT ON TABLE model_runs IS
    'Registro histórico de todos los entrenamientos de modelos ML. '
    'Cada fila es una ejecución de train_and_evaluate() o retrain_all(). '
    'El modelo activo para un slot es el de mayor directional_acc con status=ok.';

COMMENT ON COLUMN model_runs.ticker IS
    'Identificador del activo financiero. E.g. SPY, QQQ.';

COMMENT ON COLUMN model_runs.model_name IS
    'Clave en MODEL_REGISTRY. E.g. xgboost, lstm, ridge.';

COMMENT ON COLUMN model_runs.granularity IS
    'Resolución temporal del modelo: daily, weekly o monthly.';

COMMENT ON COLUMN model_runs.horizon IS
    'Períodos hacia adelante que predice el modelo. '
    'En días de trading (daily): 1=1d, 5=1semana, 21=1mes.';

COMMENT ON COLUMN model_runs.trained_at IS
    'Timestamp UTC del INICIO del entrenamiento (no del guardado en disco). '
    'Ver corrección M1 del informe de auditoría: save_model() no sobrescribe este valor.';

COMMENT ON COLUMN model_runs.directional_acc IS
    'Métrica principal OOS: % de períodos que el modelo acierta el signo del retorno. '
    '>0.50 = útil; ~0.55 = bueno en datos financieros reales.';

COMMENT ON COLUMN model_runs.model_path IS
    'Ruta absoluta al fichero .pkl en disco. '
    'Formato: {model_dir}/{ticker}_{granularity}_{horizon}d_{model_name}_{timestamp}.pkl';

COMMENT ON COLUMN model_runs.status IS
    'ok: entrenamiento completado. error: falló (ver error_msg). running: en curso.';

-- -----------------------------------------------------------------------------
-- Vista: mejor modelo por slot (útil para la API y el frontend)
-- -----------------------------------------------------------------------------

CREATE OR REPLACE VIEW model_runs_best AS
SELECT DISTINCT ON (ticker, model_name, granularity, horizon)
    id,
    ticker,
    model_name,
    granularity,
    horizon,
    task_type,
    trained_at,
    directional_acc,
    oos_mae,
    oos_rmse,
    oos_r2,
    n_train_samples,
    model_path,
    status
FROM model_runs
WHERE status = 'ok'
  AND directional_acc IS NOT NULL
ORDER BY
    ticker, model_name, granularity, horizon,
    directional_acc DESC,
    trained_at DESC;

COMMENT ON VIEW model_runs_best IS
    'Mejor versión de cada modelo (mayor directional_acc con status=ok). '
    'Una fila por combinación (ticker, model_name, granularity, horizon). '
    'Usar para GET /api/v1/models/performance cuando se migre de glob a SQL.';

-- -----------------------------------------------------------------------------
-- Vista: comparativa de modelos por ticker/horizonte (para el dashboard)
-- -----------------------------------------------------------------------------

CREATE OR REPLACE VIEW model_runs_comparison AS
SELECT
    ticker,
    granularity,
    horizon,
    model_name,
    task_type,
    directional_acc,
    oos_mae,
    oos_rmse,
    n_train_samples,
    trained_at,
    model_path,
    RANK() OVER (
        PARTITION BY ticker, granularity, horizon
        ORDER BY directional_acc DESC NULLS LAST
    ) AS rank_by_da
FROM model_runs_best
ORDER BY ticker, granularity, horizon, directional_acc DESC;

COMMENT ON VIEW model_runs_comparison IS
    'Tabla comparativa de todos los mejores modelos para cada slot, '
    'con ranking por directional_accuracy. '
    'Corresponde directamente al response de GET /api/v1/models/performance.';

COMMIT;

-- =============================================================================
-- ROLLBACK (ejecutar en orden inverso si la migración necesita deshacerse)
-- =============================================================================
-- DROP VIEW  IF EXISTS model_runs_comparison;
-- DROP VIEW  IF EXISTS model_runs_best;
-- DROP INDEX IF EXISTS idx_model_runs_trained_at;
-- DROP INDEX IF EXISTS idx_model_runs_ticker_granularity;
-- DROP INDEX IF EXISTS idx_model_runs_slot_performance;
-- DROP TABLE IF EXISTS model_runs;
