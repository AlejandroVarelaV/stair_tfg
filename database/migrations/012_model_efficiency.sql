-- ─────────────────────────────────────────────────────────────────────────────
-- 012_model_efficiency.sql — Métricas de eficiencia de modelos.
--
-- Añade dos columnas a model_runs para cuantificar el coste computacional
-- de cada entrenamiento y comparar la eficiencia de modelos neuronales.
--
-- Motivación (TFG):
--   La comparativa LSTM vs GRU requiere datos objetivos sobre el trade-off
--   capacidad expresiva / coste. n_parameters y training_time_seconds
--   permiten construir esa tabla de comparación en la memoria.
--
-- Valores esperados:
--   - LSTM (hidden=64, layers=2, input=~57): ~62 000 parámetros
--   - GRU  (hidden=64, layers=2, input=~57): ~47 000 parámetros (~25% menos)
--   - Ridge, XGBoost, RF: NULL (el concepto de "parámetros" no aplica
--     o es muy diferente al de redes neuronales)
--
-- n_parameters : BIGINT
--   Número de parámetros entrenables de la red neuronal.
--   Calculado con sum(p.numel() for p in model.parameters() if p.requires_grad).
--   NULL para modelos no neuronales.
--
-- training_time_seconds : NUMERIC(10, 2)
--   Tiempo de reloj (wall-clock) de train_and_evaluate() completo en segundos.
--   Incluye carga de datos, walk-forward y entrenamiento final.
--   Disponible para TODOS los modelos.
-- ─────────────────────────────────────────────────────────────────────────────

BEGIN;

ALTER TABLE model_runs
    ADD COLUMN IF NOT EXISTS n_parameters          BIGINT,
    ADD COLUMN IF NOT EXISTS training_time_seconds NUMERIC(10, 2);

COMMENT ON COLUMN model_runs.n_parameters IS
    'Parámetros entrenables de la red neuronal (PyTorch). '
    'NULL para modelos no neuronales (Ridge, XGBoost, RF, etc.).';

COMMENT ON COLUMN model_runs.training_time_seconds IS
    'Tiempo de wall-clock de train_and_evaluate() en segundos. '
    'Incluye carga de datos, walk-forward y entrenamiento final.';

COMMIT;
