-- =============================================================================
-- Migración 027: flags de degeneración para serving-path
--
-- is_degenerate: predicción constante (n_unique=1, std=0) — la estrategia
--                resultante es equivalente a Buy & Hold.
-- low_signal:    señal casi-constante (std < 0.001, n_unique > 1).
-- is_calibrated: clasificador con calibración isotónica post-hoc (DM-03).
--                Existía solo en ModelMetadata del pkl; esta columna lo
--                expone en BD.
--
-- benchmark: NO se añade columna — es derivable de model_name='baseline_mean'.
--            La API/vista lo computa on-the-fly.
--
-- Poblado por: scripts/compute_degeneration_flags.py
--              Actúa sobre filas con is_deployed=TRUE.
-- =============================================================================

BEGIN;

ALTER TABLE model_runs
    ADD COLUMN IF NOT EXISTS is_degenerate
        BOOLEAN NOT NULL DEFAULT FALSE;

ALTER TABLE model_runs
    ADD COLUMN IF NOT EXISTS low_signal
        BOOLEAN NOT NULL DEFAULT FALSE;

ALTER TABLE model_runs
    ADD COLUMN IF NOT EXISTS is_calibrated
        BOOLEAN NOT NULL DEFAULT FALSE;

COMMENT ON COLUMN model_runs.is_degenerate IS
    'TRUE si el modelo predice un único valor constante sobre las últimas '
    '252 observaciones del serving-path (n_unique=1, std=0). '
    'La estrategia resultante es equivalente a Buy & Hold. '
    'Poblada por scripts/compute_degeneration_flags.py sobre is_deployed=TRUE.';

COMMENT ON COLUMN model_runs.low_signal IS
    'TRUE si el modelo produce predicciones de amplitud muy pequeña '
    '(std < 0.001 y n_unique > 1). Near-constante en la práctica. '
    'Poblada por scripts/compute_degeneration_flags.py sobre is_deployed=TRUE.';

COMMENT ON COLUMN model_runs.is_calibrated IS
    'TRUE si el modelo aplicó calibración isotónica post-hoc. '
    'Leído de ModelMetadata.is_calibrated del pkl (DM-03: antes solo en pkl). '
    'Poblada por scripts/compute_degeneration_flags.py sobre is_deployed=TRUE.';

COMMIT;

-- =============================================================================
-- ROLLBACK
-- =============================================================================
-- ALTER TABLE model_runs DROP COLUMN IF EXISTS is_degenerate;
-- ALTER TABLE model_runs DROP COLUMN IF EXISTS low_signal;
-- ALTER TABLE model_runs DROP COLUMN IF EXISTS is_calibrated;
