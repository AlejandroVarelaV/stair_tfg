"""
data_pipeline/tests/test_monthly_retrain_preflight.py
=========================================================
Entregable K — preflight_orphaned_pkls() / check_no_orphaned_pkls(), Fase 2
de scripts/monthly_retrain.py.

Solo comprueba disco -> BD (cada .pkl en la raíz de MODEL_DIR con fila
pública en model_runs), nunca al revés — filas con model_path muerto son
ruido histórico inofensivo, no se comprueban aquí. El glob es plano (no
desciende a subdirectorios), así que ni models/users/{id}/ ni
models/_pendiente/ entran en el chequeo — se verifica explícitamente con un
fichero "huérfano" colocado en un subdirectorio.

Requiere Postgres real en DATABASE_URL — se omite (pytest.skip) si no hay
conexión.
"""

from __future__ import annotations

import os
import sys
import tempfile

import pytest
from sqlalchemy import create_engine, text

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

TICKER = "QATEST3"
MODEL_NAME = "ridge"
GRANULARITY = "daily"
HORIZON = 1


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


def _save_pkl(tmpdir: str, trained_at: str, ticker: str = TICKER) -> str:
    from data_pipeline.ml.models.registry import get_model
    from data_pipeline.ml.serialization import ModelMetadata, save_model

    model_obj = get_model(MODEL_NAME)
    model_obj._is_fitted = True
    meta = ModelMetadata(
        model_name=MODEL_NAME, ticker=ticker, granularity=GRANULARITY,
        horizon=HORIZON, task_type="regression",
        feature_cols=["f1"], oos_metrics={},
        directional_acc=0.55, oos_sharpe=0.10,
        trained_at=trained_at, n_train_samples=100, model_params={},
        run_tag="default",
    )
    return save_model(model_obj, meta, model_dir=tmpdir)


def _insert_model_run(conn, model_path: str, owner_user_id=None) -> int:
    row = conn.execute(
        text(
            """
            INSERT INTO model_runs (
                ticker, model_name, granularity, horizon, task_type,
                trained_at, status, model_path, run_tag, is_deployed, owner_user_id
            ) VALUES (
                :ticker, :model_name, :granularity, :horizon, 'regression',
                '2026-06-09T10:00:00+00:00', 'ok', :model_path, 'default', FALSE, :owner_user_id
            ) RETURNING id
            """
        ),
        {
            "ticker": TICKER, "model_name": MODEL_NAME, "granularity": GRANULARITY,
            "horizon": HORIZON, "model_path": model_path, "owner_user_id": owner_user_id,
        },
    ).fetchone()
    return int(row[0])


def _cleanup(engine, ids):
    if not ids:
        return
    with engine.begin() as conn:
        conn.execute(text("DELETE FROM model_runs WHERE id = ANY(:ids)"), {"ids": ids})


def _get_valid_user_id(engine):
    with engine.connect() as conn:
        row = conn.execute(text("SELECT id FROM users ORDER BY id LIMIT 1")).fetchone()
    if row is None:
        pytest.skip("No hay usuarios en la BD de test para probar owner_user_id.")
    return int(row[0])


class TestPreflightOrphanedPkls:
    def test_empty_model_dir_returns_no_orphans(self, db_engine):
        from scripts.monthly_retrain import preflight_orphaned_pkls

        with tempfile.TemporaryDirectory() as tmpdir:
            assert preflight_orphaned_pkls(db_engine, tmpdir) == []

    def test_no_orphans_when_pkl_has_matching_public_row(self, db_engine):
        from scripts.monthly_retrain import preflight_orphaned_pkls

        with tempfile.TemporaryDirectory() as tmpdir:
            path = _save_pkl(tmpdir, "2026-06-09T10:00:00+00:00")
            with db_engine.begin() as conn:
                run_id = _insert_model_run(conn, path, owner_user_id=None)
            try:
                orphans = preflight_orphaned_pkls(db_engine, tmpdir)
                assert orphans == []
            finally:
                _cleanup(db_engine, [run_id])

    def test_detects_orphan_pkl_without_any_db_row(self, db_engine):
        from scripts.monthly_retrain import preflight_orphaned_pkls

        with tempfile.TemporaryDirectory() as tmpdir:
            path = _save_pkl(tmpdir, "2026-06-09T10:00:00+00:00")
            orphans = preflight_orphaned_pkls(db_engine, tmpdir)
            assert orphans == [os.path.basename(path)]

    def test_private_row_does_not_count_as_covering_the_orphan(self, db_engine):
        """
        Solo filas PÚBLICAS (owner_user_id IS NULL) cuentan como cobertura.
        Un .pkl cuyo único model_path coincidente en BD es una fila privada
        sigue siendo huérfano para el pool público.
        """
        from scripts.monthly_retrain import preflight_orphaned_pkls

        user_id = _get_valid_user_id(db_engine)
        with tempfile.TemporaryDirectory() as tmpdir:
            path = _save_pkl(tmpdir, "2026-06-09T10:00:00+00:00")
            with db_engine.begin() as conn:
                run_id = _insert_model_run(conn, path, owner_user_id=user_id)
            try:
                orphans = preflight_orphaned_pkls(db_engine, tmpdir)
                assert orphans == [os.path.basename(path)]
            finally:
                _cleanup(db_engine, [run_id])

    def test_ignores_pkls_in_subdirectories(self, db_engine):
        """
        El glob es plano — no desciende a subdirectorios. Simula tanto
        models/users/{id}/ como models/_pendiente/: un .pkl sin fila pública
        colocado en un subdirectorio NO debe reportarse como huérfano.
        """
        from scripts.monthly_retrain import preflight_orphaned_pkls

        with tempfile.TemporaryDirectory() as tmpdir:
            subdir = os.path.join(tmpdir, "_pendiente")
            os.makedirs(subdir)
            _save_pkl(subdir, "2026-06-09T10:00:00+00:00")  # nunca registrado, en subdir

            orphans = preflight_orphaned_pkls(db_engine, tmpdir)
            assert orphans == []

    def test_check_no_orphaned_pkls_raises_phase_failure_with_gate_phase(self, db_engine):
        from scripts.monthly_retrain import check_no_orphaned_pkls, PhaseFailure

        with tempfile.TemporaryDirectory() as tmpdir:
            path = _save_pkl(tmpdir, "2026-06-09T10:00:00+00:00")
            with pytest.raises(PhaseFailure) as excinfo:
                check_no_orphaned_pkls(db_engine, tmpdir)
            assert excinfo.value.phase == "GATE"
            assert os.path.basename(path) in excinfo.value.reason

    def test_check_no_orphaned_pkls_passes_silently_when_clean(self, db_engine):
        from scripts.monthly_retrain import check_no_orphaned_pkls

        with tempfile.TemporaryDirectory() as tmpdir:
            check_no_orphaned_pkls(db_engine, tmpdir)  # no debe lanzar
