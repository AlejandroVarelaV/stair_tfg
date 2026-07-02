-- =============================================================================
-- Migración 026: run_tag + is_deployed + vistas HPO/deployed + ranking oos_sharpe
-- =============================================================================
-- Soporta el doble run del reentrenamiento definitivo:
--   run_tag='hpo'     → run con Optuna nested HPO
--   run_tag='default' → run con hiperparámetros por defecto
--   run_tag=NULL      → runs legacy (antes de esta migración)
--
-- is_deployed=TRUE marca el único run activo en producción para cada slot.
-- Exactamente un TRUE por (ticker, model_name, granularity, horizon).
-- El UPDATE de despliegue post-retrain establece estos flags.
--
-- La vista model_runs_best se actualiza para rankear por oos_sharpe DESC
-- en lugar de directional_acc DESC, alineándose con el objetivo económico.
-- =============================================================================

BEGIN;

-- ── Nuevas columnas en model_runs ──────────────────────────────────────────── #

ALTER TABLE model_runs
    ADD COLUMN IF NOT EXISTS run_tag
        VARCHAR(20) DEFAULT NULL
        CONSTRAINT model_runs_run_tag_valid
            CHECK (run_tag IS NULL OR run_tag IN ('hpo', 'default'));

ALTER TABLE model_runs
    ADD COLUMN IF NOT EXISTS is_deployed
        BOOLEAN NOT NULL DEFAULT FALSE;

COMMENT ON COLUMN model_runs.run_tag IS
    '''hpo'' | ''default'' | NULL (legacy pre-026). '
    'Distingue los dos runs del doble experimento comparativo. '
    'NULL = run anterior a esta migración (tratado como default a efectos de la API).';

COMMENT ON COLUMN model_runs.is_deployed IS
    'TRUE: run activo en producción para este slot. '
    'Exactamente un TRUE por (ticker, model_name, granularity, horizon) a la vez. '
    'La API y get_best_model() prefieren is_deployed=TRUE. '
    'El UPDATE de despliegue post-retrain establece estos flags.';

-- ── Vista: run desplegado por slot (reemplaza model_runs_best como fuente de verdad) #

CREATE OR REPLACE VIEW model_runs_deployed AS
SELECT DISTINCT ON (ticker, model_name, granularity, horizon)
    id,
    ticker,
    model_name,
    granularity,
    horizon,
    task_type,
    run_tag,
    trained_at,
    directional_acc,
    oos_sharpe,
    oos_mae,
    oos_rmse,
    oos_r2,
    oos_accuracy,
    oos_f1,
    oos_roc_auc,
    oos_recall_bearish,
    optuna_dsr,
    n_train_samples,
    model_path,
    status,
    is_deployed
FROM model_runs
WHERE status = 'ok'
  AND is_deployed = TRUE
ORDER BY
    ticker, model_name, granularity, horizon,
    trained_at DESC;

COMMENT ON VIEW model_runs_deployed IS
    'Un run por slot (ticker, model_name, granularity, horizon) con is_deployed=TRUE. '
    'Fuente de verdad para la API en producción post-retrain definitivo. '
    'Pre-retrain: usar model_runs_best (ranking por oos_sharpe).';

-- ── Vista: comparación HPO vs default (daily, post-retrain definitivo) ──────── #

CREATE OR REPLACE VIEW model_runs_comparison_hpo AS
SELECT
    ticker,
    granularity,
    horizon,
    model_name,
    task_type,
    run_tag,
    directional_acc,
    oos_sharpe,
    oos_mae,
    oos_rmse,
    oos_r2,
    oos_accuracy,
    oos_f1,
    oos_roc_auc,
    oos_recall_bearish,
    optuna_dsr,
    n_train_samples,
    training_time_seconds,
    trained_at,
    model_path
FROM model_runs
WHERE run_tag IN ('hpo', 'default')
  AND status = 'ok'
ORDER BY
    ticker, granularity, horizon, model_name, run_tag;

COMMENT ON VIEW model_runs_comparison_hpo IS
    'Comparativa HPO vs default del reentrenamiento definitivo. '
    'Incluye todas las métricas OOS para el informe de resultados. '
    'Combinar con la fila Buy&Hold (Sharpe=0.558) para la tabla del TFG.';

-- ── model_runs_best: DROP primero (columnas cambian), recrear con nuevo ranking ── #
-- La versión de 004_model_runs.sql no tenía run_tag, oos_sharpe ni is_deployed.
-- CREATE OR REPLACE no puede cambiar el orden/nombres de columnas existentes.
DROP VIEW IF EXISTS model_runs_comparison CASCADE;
DROP VIEW IF EXISTS model_runs_best CASCADE;

-- ── model_runs_best: nuevo ranking por oos_sharpe DESC NULLS LAST ────────────── #
-- Cambia el criterio de selección de directional_acc a oos_sharpe para alinearse
-- con el objetivo económico declarado del sistema.
-- Fallback legacy: directional_acc DESC (runs anteriores a migración 023 sin oos_sharpe).

CREATE OR REPLACE VIEW model_runs_best AS
SELECT DISTINCT ON (ticker, model_name, granularity, horizon)
    id,
    ticker,
    model_name,
    granularity,
    horizon,
    task_type,
    run_tag,
    trained_at,
    directional_acc,
    oos_sharpe,
    oos_mae,
    oos_rmse,
    oos_r2,
    oos_accuracy,
    oos_f1,
    oos_roc_auc,
    oos_recall_bearish,
    optuna_dsr,
    n_train_samples,
    model_path,
    status,
    is_deployed
FROM model_runs
WHERE status = 'ok'
ORDER BY
    ticker, model_name, granularity, horizon,
    oos_sharpe   DESC NULLS LAST,
    directional_acc DESC,
    trained_at   DESC;

COMMENT ON VIEW model_runs_best IS
    'Mejor versión de cada slot (mayor oos_sharpe con status=ok). '
    'Post-migración 026: también expone run_tag e is_deployed. '
    'Fallback: directional_acc para runs legacy sin oos_sharpe (pre-migración 023).';

-- Actualizar también model_runs_comparison para consistencia con nuevo ranking
CREATE OR REPLACE VIEW model_runs_comparison AS
SELECT
    ticker,
    granularity,
    horizon,
    model_name,
    task_type,
    directional_acc,
    oos_sharpe,
    oos_mae,
    oos_rmse,
    n_train_samples,
    trained_at,
    model_path,
    RANK() OVER (
        PARTITION BY ticker, granularity, horizon
        ORDER BY oos_sharpe DESC NULLS LAST, directional_acc DESC NULLS LAST
    ) AS rank_by_sharpe
FROM model_runs_best
ORDER BY ticker, granularity, horizon, oos_sharpe DESC NULLS LAST;

COMMIT;

-- =============================================================================
-- ROLLBACK
-- =============================================================================
-- DROP VIEW  IF EXISTS model_runs_comparison;
-- DROP VIEW  IF EXISTS model_runs_best;
-- DROP VIEW  IF EXISTS model_runs_comparison_hpo;
-- DROP VIEW  IF EXISTS model_runs_deployed;
-- ALTER TABLE model_runs DROP COLUMN IF EXISTS is_deployed;
-- ALTER TABLE model_runs DROP COLUMN IF EXISTS run_tag;
-- (Restaurar luego las versiones originales de model_runs_best / model_runs_comparison
--  desde 004_model_runs.sql si necesario)
