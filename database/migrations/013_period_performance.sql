-- ─────────────────────────────────────────────────────────────────────────────
-- 013_period_performance.sql — Métricas de modelos por régimen de mercado.
--
-- Almacena el rendimiento de cada model_run desagregado en subperiodos
-- temporales: años naturales + regímenes de mercado nombrados (dotcom,
-- GFC, bull post-COVID, etc.).
--
-- Motivación (TFG):
--   Un modelo puede tener buenas métricas OOS globales pero fallar en
--   mercados bajistas o periodos de alta volatilidad. Esta tabla permite
--   analizar la robustez del modelo por régimen — sección clave de la
--   memoria del TFG (comparativa LSTM vs GRU en distintos ciclos).
--
-- Periodos soportados (period_label):
--   Anuales  : "2000", "2001", ..., "2026"
--   Regímenes: "dotcom_bust", "post_dotcom_bull", "gfc", "long_bull",
--              "covid_crash", "post_covid_bull", "fed_bear",
--              "recovery_2023", "current"
--
-- Notas sobre la cardinalidad:
--   Una fila por (model_run_id, period_label). Un model_run típico
--   generará ~27 filas (años 2000-2026) + hasta 9 régimen = ~36 filas.
--   Con 100 model_runs = ~3600 filas. Tabla pequeña, sin particionado.
-- ─────────────────────────────────────────────────────────────────────────────

BEGIN;

CREATE TABLE IF NOT EXISTS model_performance_by_period (
    id              SERIAL PRIMARY KEY,
    model_run_id    INTEGER REFERENCES model_runs(id) ON DELETE CASCADE,
    model_name      VARCHAR(50)  NOT NULL,
    ticker          VARCHAR(10)  NOT NULL,

    -- Identificador del subperiodo (año o régimen nombrado)
    period_label    VARCHAR(50)  NOT NULL,
    -- "annual" | "regime"
    period_type     VARCHAR(10)  NOT NULL DEFAULT 'annual',
    period_start    DATE         NOT NULL,
    period_end      DATE         NOT NULL,

    -- Número de días de trading del periodo cubiertos por las predicciones OOS
    n_predictions   INTEGER      NOT NULL CHECK (n_predictions >= 0),

    -- Métricas principales (NULL si no hay suficientes datos o no aplica)
    directional_accuracy    DOUBLE PRECISION CHECK (directional_accuracy BETWEEN 0 AND 1),
    auc_roc                 DOUBLE PRECISION CHECK (auc_roc BETWEEN 0 AND 1),
    mae                     DOUBLE PRECISION,
    mean_predicted          DOUBLE PRECISION,
    mean_actual             DOUBLE PRECISION,

    -- Unicidad: un model_run tiene una sola fila por periodo
    CONSTRAINT mpbp_uk UNIQUE (model_run_id, period_label)
);

-- Índices para los patrones de acceso más frecuentes
CREATE INDEX IF NOT EXISTS idx_mpbp_model_run
    ON model_performance_by_period (model_run_id);

CREATE INDEX IF NOT EXISTS idx_mpbp_ticker_model
    ON model_performance_by_period (ticker, model_name);

CREATE INDEX IF NOT EXISTS idx_mpbp_period_label
    ON model_performance_by_period (period_label);

COMMENT ON TABLE model_performance_by_period IS
    'Métricas OOS de cada model_run desagregadas por año o régimen de mercado. '
    'Poblada por training.py tras el walk-forward. '
    'Usada por GET /api/v1/models/performance/by-period.';

COMMENT ON COLUMN model_performance_by_period.period_label IS
    'Año ("2020") o régimen nombrado ("gfc", "covid_crash", etc.).';

COMMENT ON COLUMN model_performance_by_period.period_type IS
    '"annual" para años naturales, "regime" para regímenes de mercado nombrados.';

COMMENT ON COLUMN model_performance_by_period.n_predictions IS
    'Días de trading OOS del periodo. Periodos con n_predictions=0 no se insertan.';

COMMIT;
