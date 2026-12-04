-- =============================================================================
-- Migración 041 (PROPUESTA — NO aplicada): snapshot de despliegue en tabla
--
-- El snapshot de rollback de la Fase 3 del reentreno mensual
-- (scripts/monthly_retrain.py) vivía en un fichero de texto bajo logs/.
-- Verificado en el docker-compose.yml del servidor: los únicos volúmenes
-- del worker son models_data y el secreto de GCP — logs/ no está montado
-- (y está en .gitignore). El snapshot y el STATE_FILE del delta de
-- degeneración vivían en el filesystem efímero del contenedor y se perdían
-- en el primer `docker compose up -d --force-recreate`, el ciclo de
-- despliegue normal — justo cuando más se necesitaría un rollback.
--
-- El STATE_FILE del delta (scripts/compute_degeneration_flags.py) es
-- cosmético — informa una variación, no permite deshacer nada — y se queda
-- en fichero. El snapshot de is_deployed SÍ es el mecanismo de rollback:
-- pasa a tabla.
--
-- Una fila por slot público y por corrida de snapshot; snapshot_batch
-- agrupa todas las filas de una misma ejecución de la Fase 3 (incluso
-- entre reinicios del contenedor, ver H: docker compose run --rm), para
-- poder revertir la promoción de un mes concreto completo.
--
-- Poblada por: scripts/monthly_retrain.py::snapshot_deployed() (Fase 3,
--              ANTES de reentrenar — snapshotea el estado is_deployed
--              previo a esa corrida). Si esta tabla no existe, esa fase
--              ABORTA en vez de degradar silenciosamente a un fichero
--              efímero (eso resucitaría el mismo bug sin avisar).
-- =============================================================================

BEGIN;

CREATE TABLE IF NOT EXISTS deployment_snapshots (
    id             BIGSERIAL      PRIMARY KEY,
    snapshot_batch TIMESTAMPTZ    NOT NULL,
    model_run_id   BIGINT         NOT NULL REFERENCES model_runs(id) ON DELETE CASCADE,
    ticker         VARCHAR(20)    NOT NULL,
    model_name     VARCHAR(50)    NOT NULL,
    granularity    VARCHAR(20)    NOT NULL,
    horizon        SMALLINT       NOT NULL,
    run_tag        VARCHAR(20),
    model_path     TEXT,
    created_at     TIMESTAMPTZ    NOT NULL DEFAULT NOW()
);

CREATE INDEX IF NOT EXISTS idx_deployment_snapshots_batch
    ON deployment_snapshots (snapshot_batch);

-- Consulta patrón: "¿qué estaba desplegado en este slot en el snapshot X?"
CREATE INDEX IF NOT EXISTS idx_deployment_snapshots_slot
    ON deployment_snapshots (ticker, model_name, granularity, horizon, snapshot_batch DESC);

COMMENT ON TABLE deployment_snapshots IS
    'Snapshot de is_deployed=TRUE tomado por scripts/monthly_retrain.py '
    '(Fase 3, antes de reentrenar), una fila por slot público y por corrida. '
    'Sobrevive a `docker compose up -d --force-recreate` (tabla, no fichero '
    'en un volumen no montado). Permite revertir la promoción de un mes '
    'concreto — ver procedimiento en el comentario de snapshot_batch.';

COMMENT ON COLUMN deployment_snapshots.snapshot_batch IS
    'Mismo timestamp UTC (inicio de la Fase 3) para todas las filas de una '
    'misma corrida — agrupa el lote. '
    'Para revertir la promoción a este snapshot: '
    'BEGIN; '
    'UPDATE model_runs SET is_deployed = FALSE WHERE owner_user_id IS NULL; '
    'UPDATE model_runs SET is_deployed = TRUE '
    '  WHERE id IN (SELECT model_run_id FROM deployment_snapshots WHERE snapshot_batch = :batch); '
    'COMMIT; '
    '-- Verificar después con verify_promotion_matches_disk() (puede divergir '
    '-- de disco si los .pkl del snapshot ya fueron borrados por retención).';

COMMIT;

-- =============================================================================
-- ROLLBACK
-- =============================================================================
-- DROP TABLE IF EXISTS deployment_snapshots;
