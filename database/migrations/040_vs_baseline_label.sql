-- =============================================================================
-- Migración 040 (PROPUESTA — NO aplicada): comparación contra baseline_mean
--
-- vs_baseline_sharpe_delta: oos_sharpe(modelo) - oos_sharpe(baseline_mean)
--                            para el mismo (ticker, granularity, horizon).
--                            Hecho medido, no un veredicto — ningún umbral
--                            inventado, solo la resta.
-- beats_baseline:            vs_baseline_sharpe_delta > 0. NULL si no se
--                            pudo calcular (falta oos_sharpe en el modelo o
--                            en el benchmark).
--
-- baseline_mean queda EXCLUIDO de ambas columnas (NULL en su propia fila) —
-- no se compara consigo mismo, igual que is_degenerate/low_signal en la
-- migración 027.
--
-- Ancla: el baseline_mean DESPLEGADO del MISMO slot (ticker, granularity,
-- horizon). Auditoría 2026-08: existe exactamente 1 baseline_mean desplegado
-- por cada uno de los 8 slots públicos (daily 1/5/21, weekly 1/5/21, monthly
-- 1/5), 10 modelos por slot, 80 en total. Si algún día faltara el benchmark
-- de un slot, scripts/compute_degeneration_flags.py cae a un ancla de
-- oos_sharpe=0 en vez de dejar el slot sin etiquetar.
--
-- Poblado por: scripts/compute_degeneration_flags.py — misma pasada que los
--              flags de degeneración (Fase 6 ETIQUETADO del reentreno
--              mensual, scripts/monthly_retrain.py). Actúa sobre filas con
--              is_deployed=TRUE, igual que 027. El script ya comprueba en
--              runtime si estas columnas existen (information_schema) antes
--              de escribirlas, así que es seguro ejecutarlo ANTES de aplicar
--              esta migración — simplemente omite el UPDATE de estas dos
--              columnas y lo deja logueado.
--
-- NO ES UNA DECISIÓN DE RETIRADA: solo etiqueta y persiste el hecho medido.
-- Qué hacer con un modelo que no bate a su benchmark sigue siendo una
-- decisión del operador — todos los modelos se siguen mostrando en la UI.
-- =============================================================================

BEGIN;

ALTER TABLE model_runs
    ADD COLUMN IF NOT EXISTS vs_baseline_sharpe_delta
        NUMERIC(8, 4) NULL;

ALTER TABLE model_runs
    ADD COLUMN IF NOT EXISTS beats_baseline
        BOOLEAN NULL;

COMMENT ON COLUMN model_runs.vs_baseline_sharpe_delta IS
    'oos_sharpe(este modelo) - oos_sharpe(baseline_mean desplegado del mismo '
    'ticker/granularity/horizon). Hecho medido, no un veredicto de retirada. '
    'NULL en la fila de baseline_mean (no se compara consigo mismo) y cuando '
    'falta oos_sharpe en cualquiera de los dos lados. '
    'Poblada por scripts/compute_degeneration_flags.py sobre is_deployed=TRUE.';

COMMENT ON COLUMN model_runs.beats_baseline IS
    'TRUE si vs_baseline_sharpe_delta > 0 (bate a Buy & Hold vía baseline_mean). '
    'NULL en la fila de baseline_mean y cuando no se pudo calcular el delta. '
    'Solo informativo: no afecta a is_deployed ni retira modelos automáticamente.';

COMMIT;

-- =============================================================================
-- ROLLBACK
-- =============================================================================
-- ALTER TABLE model_runs DROP COLUMN IF EXISTS vs_baseline_sharpe_delta;
-- ALTER TABLE model_runs DROP COLUMN IF EXISTS beats_baseline;
