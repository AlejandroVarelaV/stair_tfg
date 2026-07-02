-- =============================================================================
-- Migración 024: model_runs.optuna_dsr — DSR del estudio HPO del modelo final
-- =============================================================================
-- Añade una columna nullable para el Deflated Sharpe Ratio (OPT-04) calculado
-- durante la optimización de hiperparámetros del modelo final (Flujo A nested).
--
-- Diseño:
--   optuna_dsr DOUBLE PRECISION NULL — filas antiguas quedan NULL.
--   El valor lo escribe _register_model_run en training.py a partir de
--   TrainingResult.hpo_dsr, que a su vez viene del estudio HPO del modelo final
--   (optimize_hyperparams sobre X completo, post walk-forward).
--
-- Interpretación (ver docs/FRENTE_D_IMPLEMENTATION.md §DSR):
--   DSR ∈ [0, 1]: probabilidad de que el Sharpe real supere 0 una vez corregida
--   la inflación por selección del mejor de N trials. Es una métrica IN-SAMPLE
--   del estudio HPO, NO el Sharpe OOS nested.
--   NULL ⟺ modelo entrenado sin HPO (use_hpo=False) o anterior a esta migración.
-- =============================================================================

BEGIN;

ALTER TABLE model_runs
    ADD COLUMN IF NOT EXISTS optuna_dsr DOUBLE PRECISION
        CONSTRAINT model_runs_optuna_dsr_range
            CHECK (optuna_dsr IS NULL OR (optuna_dsr >= 0 AND optuna_dsr <= 1));

COMMENT ON COLUMN model_runs.optuna_dsr IS
    'Deflated Sharpe Ratio del estudio HPO del modelo final (OPT-04). '
    'Valor en [0,1]: probabilidad de que el Sharpe real > 0 ajustado por '
    'selección del mejor de N trials (Bailey & López de Prado 2014). '
    'Interpretación IN-SAMPLE del estudio HPO, no Sharpe OOS nested. '
    'NULL si use_hpo=False o modelo anterior a migración 024.';

COMMIT;

-- =============================================================================
-- ROLLBACK
-- =============================================================================
-- ALTER TABLE model_runs
--     DROP COLUMN IF EXISTS optuna_dsr;
