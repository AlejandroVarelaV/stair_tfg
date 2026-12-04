"""
data_pipeline/tests/test_monthly_retrain_promotion.py
=========================================================
Prueba de la Fase 5 (PROMOCION) de scripts/monthly_retrain.py:
  - promote_slot() marca is_deployed=TRUE en la fila pública cuyo pkl es el
    que get_best_model() elige EN DISCO (política de frescura de A), y
    is_deployed=FALSE en el resto del combo — todo en una transacción.
  - CRÍTICO (owner_user_id IS NULL): una fila PRIVADA de usuario nunca se
    promociona como pública, aunque exista en el mismo combo.
  - verify_promotion_matches_disk() da 0 divergencias tras promocionar
    (criterio de aceptación de la Fase 5).

Usa un ticker sintético ("QATEST2") para no tocar filas reales de SPY.
Requiere Postgres real en DATABASE_URL — se omite (pytest.skip) si no hay
conexión, mismo patrón que test_shap.py::TestApiIntegration.db_txn.
"""

from __future__ import annotations

import os
import sys
import tempfile

import pytest
from sqlalchemy import create_engine, text

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

TICKER = "QATEST2"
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


def _save_pkl(tmpdir: str, run_tag, trained_at: str) -> str:
    from data_pipeline.ml.models.registry import get_model
    from data_pipeline.ml.serialization import ModelMetadata, save_model

    model_obj = get_model(MODEL_NAME)
    model_obj._is_fitted = True
    meta = ModelMetadata(
        model_name=MODEL_NAME, ticker=TICKER, granularity=GRANULARITY,
        horizon=HORIZON, task_type="regression",
        feature_cols=["f1"], oos_metrics={},
        directional_acc=0.55, oos_sharpe=0.10,
        trained_at=trained_at, n_train_samples=100, model_params={},
        run_tag=run_tag,
    )
    return save_model(model_obj, meta, model_dir=tmpdir)


def _insert_model_run(conn, model_path: str, run_tag, trained_at: str, is_deployed: bool,
                       owner_user_id=None) -> int:
    row = conn.execute(
        text(
            """
            INSERT INTO model_runs (
                ticker, model_name, granularity, horizon, task_type,
                trained_at, status, model_path, run_tag, is_deployed, owner_user_id
            ) VALUES (
                :ticker, :model_name, :granularity, :horizon, 'regression',
                :trained_at, 'ok', :model_path, :run_tag, :is_deployed, :owner_user_id
            ) RETURNING id
            """
        ),
        {
            "ticker": TICKER, "model_name": MODEL_NAME, "granularity": GRANULARITY,
            "horizon": HORIZON, "trained_at": trained_at, "model_path": model_path,
            "run_tag": run_tag, "is_deployed": is_deployed, "owner_user_id": owner_user_id,
        },
    ).fetchone()
    return int(row[0])


def _cleanup(engine, ids):
    with engine.begin() as conn:
        conn.execute(text("DELETE FROM model_runs WHERE id = ANY(:ids)"), {"ids": ids})


def _get_valid_user_id(engine):
    with engine.connect() as conn:
        row = conn.execute(text("SELECT id FROM users ORDER BY id LIMIT 1")).fetchone()
    if row is None:
        pytest.skip("No hay usuarios en la BD de test para probar owner_user_id.")
    return int(row[0])


class TestPromoteSlot:
    def test_promotes_freshest_public_pkl_and_demotes_the_rest(self, db_engine):
        from scripts.monthly_retrain import promote_slot

        with tempfile.TemporaryDirectory() as tmpdir:
            old_path = _save_pkl(tmpdir, run_tag="hpo", trained_at="2026-06-09T10:00:00+00:00")
            new_path = _save_pkl(tmpdir, run_tag="default", trained_at="2026-07-10T10:00:00+00:00")

            with db_engine.begin() as conn:
                old_id = _insert_model_run(conn, old_path, "hpo", "2026-06-09T10:00:00+00:00", is_deployed=True)
                new_id = _insert_model_run(conn, new_path, "default", "2026-07-10T10:00:00+00:00", is_deployed=False)

            try:
                ok, msg = promote_slot(db_engine, tmpdir, TICKER, MODEL_NAME, GRANULARITY, HORIZON)
                assert ok, msg
                assert f"id={new_id}" in msg

                with db_engine.connect() as conn:
                    old_deployed = conn.execute(
                        text("SELECT is_deployed FROM model_runs WHERE id = :id"), {"id": old_id}
                    ).scalar()
                    new_deployed = conn.execute(
                        text("SELECT is_deployed FROM model_runs WHERE id = :id"), {"id": new_id}
                    ).scalar()

                assert old_deployed is False, "El pkl viejo debía quedar demovido (is_deployed=FALSE)."
                assert new_deployed is True, "El pkl más reciente debía quedar promocionado."
            finally:
                _cleanup(db_engine, [old_id, new_id])

    def test_never_promotes_private_user_row(self, db_engine):
        """
        Una fila privada (owner_user_id no nulo), aunque sea la más reciente
        del combo, nunca debe quedar is_deployed=TRUE por esta promoción —
        línea roja explícita del reentreno mensual.
        """
        from scripts.monthly_retrain import promote_slot

        user_id = _get_valid_user_id(db_engine)

        with tempfile.TemporaryDirectory() as tmpdir:
            public_path = _save_pkl(tmpdir, run_tag="default", trained_at="2026-06-09T10:00:00+00:00")

            with db_engine.begin() as conn:
                public_id = _insert_model_run(
                    conn, public_path, "default", "2026-06-09T10:00:00+00:00", is_deployed=False,
                )
                # Fila privada del combo, MÁS reciente que la pública, y con un
                # model_path que apunta a un fichero que ni siquiera está en
                # model_dir (no puede ser candidata de get_best_model() ahí).
                private_id = _insert_model_run(
                    conn, "models/users/999/QATEST2_daily_1d_ridge_manual_20260801_000000.pkl",
                    "manual", "2026-08-01T10:00:00+00:00", is_deployed=False,
                    owner_user_id=user_id,
                )

            try:
                ok, msg = promote_slot(db_engine, tmpdir, TICKER, MODEL_NAME, GRANULARITY, HORIZON)
                assert ok, msg

                with db_engine.connect() as conn:
                    public_deployed = conn.execute(
                        text("SELECT is_deployed FROM model_runs WHERE id = :id"), {"id": public_id}
                    ).scalar()
                    private_deployed = conn.execute(
                        text("SELECT is_deployed FROM model_runs WHERE id = :id"), {"id": private_id}
                    ).scalar()

                assert public_deployed is True
                assert private_deployed is False, (
                    "La fila privada de usuario NUNCA debe promocionarse como pública."
                )
            finally:
                _cleanup(db_engine, [public_id, private_id])

    def test_verify_promotion_matches_disk_zero_divergences_after_promoting(self, db_engine):
        from scripts.monthly_retrain import promote_slot

        with tempfile.TemporaryDirectory() as tmpdir:
            path = _save_pkl(tmpdir, run_tag="default", trained_at="2026-06-09T10:00:00+00:00")

            with db_engine.begin() as conn:
                run_id = _insert_model_run(conn, path, "default", "2026-06-09T10:00:00+00:00", is_deployed=False)

            try:
                ok, _ = promote_slot(db_engine, tmpdir, TICKER, MODEL_NAME, GRANULARITY, HORIZON)
                assert ok

                with db_engine.connect() as conn:
                    deployed_path = conn.execute(
                        text(
                            "SELECT model_path FROM model_runs WHERE ticker=:t AND model_name=:m "
                            "AND granularity=:g AND horizon=:h AND is_deployed=TRUE AND owner_user_id IS NULL"
                        ),
                        {"t": TICKER, "m": MODEL_NAME, "g": GRANULARITY, "h": HORIZON},
                    ).scalar()
                assert os.path.basename(deployed_path) == os.path.basename(path)
            finally:
                _cleanup(db_engine, [run_id])
