"""
data_pipeline/tests/test_monthly_retrain_snapshot.py
========================================================
Entregable G — Fase 3 (SNAPSHOT) de scripts/monthly_retrain.py.

El snapshot de is_deployed=TRUE pasa de fichero (efímero: logs/ no está
montado como volumen en el worker, se pierde en cada `docker compose up -d
--force-recreate`) a la tabla `deployment_snapshots` (migración 041,
PROPUESTA — NO aplicada). Sin la tabla, snapshot_deployed() debe abortar
ruidosamente (PhaseFailure) en vez de degradar en silencio a un fichero —
eso resucitaría el mismo bug sin avisar a nadie.

Este test corre contra un Postgres real SIN la migración 041 aplicada (el
estado actual, tanto local como en producción) — es la condición real, no
una simulación.
"""

from __future__ import annotations

import os
import sys

import pytest
from sqlalchemy import create_engine, text

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


def _db_engine():
    db_url = os.environ.get("DATABASE_URL", "postgresql:///market_data")
    try:
        engine = create_engine(db_url, pool_pre_ping=True)
        with engine.connect() as probe:
            probe.execute(text("SELECT 1"))
        return engine
    except Exception as exc:  # pragma: no cover - depende del entorno
        pytest.skip(f"No se puede conectar a la BD de test: {exc}")


@pytest.fixture
def db_engine():
    engine = _db_engine()
    yield engine
    engine.dispose()


class TestSnapshotDeployedFailsLoudWithoutTable:
    def test_table_exists_check_reflects_real_schema(self, db_engine):
        from scripts.monthly_retrain import _deployment_snapshots_table_exists

        with db_engine.connect() as conn:
            really_exists = conn.execute(
                text(
                    "SELECT count(*) FROM information_schema.tables "
                    "WHERE table_name = 'deployment_snapshots'"
                )
            ).scalar_one() == 1

        assert _deployment_snapshots_table_exists(db_engine) == really_exists

    def test_snapshot_deployed_aborts_when_table_missing(self, db_engine):
        """
        Migración 041 no aplicada (estado actual real, local y producción):
        snapshot_deployed() debe abortar con PhaseFailure(phase='SNAPSHOT'),
        nunca degradar en silencio escribiendo un fichero efímero.
        """
        from scripts.monthly_retrain import (
            _deployment_snapshots_table_exists,
            snapshot_deployed,
            PhaseFailure,
        )

        if _deployment_snapshots_table_exists(db_engine):
            pytest.skip(
                "deployment_snapshots ya existe en esta BD (¿migración 041 aplicada?) "
                "— este test solo es válido sin ella."
            )

        with pytest.raises(PhaseFailure) as excinfo:
            snapshot_deployed(db_engine, dry_run=False)

        assert excinfo.value.phase == "SNAPSHOT"
        assert "deployment_snapshots" in excinfo.value.reason
        assert "041" in excinfo.value.reason

    def test_snapshot_deployed_dry_run_also_aborts_without_table(self, db_engine):
        """
        Incluso en --dry-run debe abortar: un dry-run que "pasa" contra un
        esquema que no soporta la fase real daría una falsa sensación de
        seguridad.
        """
        from scripts.monthly_retrain import (
            _deployment_snapshots_table_exists,
            snapshot_deployed,
            PhaseFailure,
        )

        if _deployment_snapshots_table_exists(db_engine):
            pytest.skip("deployment_snapshots ya existe en esta BD.")

        with pytest.raises(PhaseFailure):
            snapshot_deployed(db_engine, dry_run=True)
