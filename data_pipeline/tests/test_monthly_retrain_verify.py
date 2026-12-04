"""
data_pipeline/tests/test_monthly_retrain_verify.py
======================================================
Fase 9 (VERIFICACION FINAL) de scripts/monthly_retrain.py — correcciones M.

M1: API_BASE_URL apunta por defecto al backend en la red interna de Compose
    (http://backend:8000), no a localhost (el propio contenedor efímero del
    reentreno, donde nunca hay nada escuchando).
M2: verify_final() agrega los fallos de las tres comprobaciones; CUALQUIER
    entrada no vacía (API inalcanzable o divergencia real) debe propagarse
    como fallo — main() la convierte en PhaseFailure("VERIFICACION", ...),
    nunca en status=OK. No poder verificar no es lo mismo que verificar bien.
M3: _verify_model_artifacts_coverage() comprueba que cada model_run
    "servible" (is_deployed=TRUE, status='ok', model_name<>'baseline_mean',
    owner_user_id IS NULL — mismo criterio que
    scripts/backfill_public_artifacts.py::SERVIBLE_QUERY) tiene fila en
    model_artifacts. GET /models/performance puede devolver 200 con esa
    tabla vacía; esta comprobación es la que detecta ese hueco.
"""

from __future__ import annotations

import os
import sys
from unittest.mock import patch

import pytest
from sqlalchemy import create_engine, text

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

TICKER = "QATEST4"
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


def _insert_model_run(conn, model_name=MODEL_NAME, is_deployed=True, status="ok") -> int:
    row = conn.execute(
        text(
            """
            INSERT INTO model_runs (
                ticker, model_name, granularity, horizon, task_type,
                trained_at, status, model_path, run_tag, is_deployed, owner_user_id
            ) VALUES (
                :ticker, :model_name, :granularity, :horizon, 'regression',
                '2026-06-09T10:00:00+00:00', :status, 'models/fake.pkl', 'default', :is_deployed, NULL
            ) RETURNING id
            """
        ),
        {
            "ticker": TICKER, "model_name": model_name, "granularity": GRANULARITY,
            "horizon": HORIZON, "status": status, "is_deployed": is_deployed,
        },
    ).fetchone()
    return int(row[0])


def _insert_artifact(conn, model_run_id: int) -> None:
    conn.execute(
        text(
            "INSERT INTO model_artifacts (model_run_id, artifact, size_bytes) "
            "VALUES (:id, :artifact, :size)"
        ),
        {"id": model_run_id, "artifact": b"fake", "size": 4},
    )


def _cleanup(engine, ids):
    if not ids:
        return
    with engine.begin() as conn:
        conn.execute(text("DELETE FROM model_runs WHERE id = ANY(:ids)"), {"ids": ids})


class TestApiBaseUrlDefault:
    def test_default_points_to_compose_backend_service_not_localhost(self):
        """
        M1: monthly_retrain.py corre en su propio contenedor (docker compose
        run --rm --no-deps) — "localhost" ahí es ese contenedor, nunca el
        backend. El backend en la red interna de Compose es "backend".
        """
        import scripts.monthly_retrain as m

        assert m.API_BASE_URL == "http://backend:8000"
        assert "localhost" not in m.API_BASE_URL


class TestModelArtifactsCoverage:
    def test_no_failures_when_servible_run_has_artifact(self, db_engine):
        from scripts.monthly_retrain import _verify_model_artifacts_coverage

        with db_engine.begin() as conn:
            run_id = _insert_model_run(conn)
            _insert_artifact(conn, run_id)
        try:
            failures = _verify_model_artifacts_coverage(db_engine)
            assert not any(f"model_run_id={run_id}" in f for f in failures)
        finally:
            _cleanup(db_engine, [run_id])

    def test_detects_servible_run_missing_artifact(self, db_engine):
        """
        M3 — el caso motivador: GET /models/performance puede devolver 200
        para este run (lee is_deployed de model_runs) aunque
        POST /predictions/model dé 404 (sin fila en model_artifacts).
        """
        from scripts.monthly_retrain import _verify_model_artifacts_coverage

        with db_engine.begin() as conn:
            run_id = _insert_model_run(conn)  # sin insertar artifact
        try:
            failures = _verify_model_artifacts_coverage(db_engine)
            assert any(f"model_run_id={run_id}" in f for f in failures)
        finally:
            _cleanup(db_engine, [run_id])

    def test_baseline_mean_excluded_even_without_artifact(self, db_engine):
        """baseline_mean nunca se sirve vía predict — no cuenta como hueco."""
        from scripts.monthly_retrain import _verify_model_artifacts_coverage

        with db_engine.begin() as conn:
            run_id = _insert_model_run(conn, model_name="baseline_mean")
        try:
            failures = _verify_model_artifacts_coverage(db_engine)
            assert not any(f"model_run_id={run_id}" in f for f in failures)
        finally:
            _cleanup(db_engine, [run_id])

    def test_non_deployed_run_missing_artifact_is_not_flagged(self, db_engine):
        """Solo is_deployed=TRUE es 'servible' — el histórico no cuenta."""
        from scripts.monthly_retrain import _verify_model_artifacts_coverage

        with db_engine.begin() as conn:
            run_id = _insert_model_run(conn, is_deployed=False)
        try:
            failures = _verify_model_artifacts_coverage(db_engine)
            assert not any(f"model_run_id={run_id}" in f for f in failures)
        finally:
            _cleanup(db_engine, [run_id])


class TestVerifyFinalAggregatesAllFailures:
    """
    M2: verify_final() debe agregar CUALQUIER fallo de las tres
    comprobaciones — el llamador (main()) trata la lista no vacía como
    PhaseFailure, sin distinguir "no se pudo contactar" de "diverge".
    """

    def test_empty_when_all_checks_pass(self, db_engine):
        from scripts.monthly_retrain import verify_final

        with patch("scripts.monthly_retrain._verify_performance_endpoint", return_value=[]), \
             patch("scripts.monthly_retrain._verify_model_artifacts_coverage", return_value=[]), \
             patch("scripts.monthly_retrain._verify_predictions_endpoint_sample", return_value=[]):
            assert verify_final(db_engine, "http://backend:8000") == []

    def test_unreachable_api_counts_as_failure(self, db_engine):
        from scripts.monthly_retrain import verify_final

        with patch(
            "scripts.monthly_retrain._verify_performance_endpoint",
            return_value=["daily/h=1: no se pudo contactar la API en http://backend:8000 (...)"],
        ), \
             patch("scripts.monthly_retrain._verify_model_artifacts_coverage", return_value=[]), \
             patch("scripts.monthly_retrain._verify_predictions_endpoint_sample", return_value=[]):
            failures = verify_final(db_engine, "http://backend:8000")
        assert len(failures) == 1
        assert "no se pudo contactar" in failures[0]

    def test_artifact_gap_counts_as_failure(self, db_engine):
        from scripts.monthly_retrain import verify_final

        with patch("scripts.monthly_retrain._verify_performance_endpoint", return_value=[]), \
             patch(
                 "scripts.monthly_retrain._verify_model_artifacts_coverage",
                 return_value=["model_run_id=999 sin fila en model_artifacts"],
             ), \
             patch("scripts.monthly_retrain._verify_predictions_endpoint_sample", return_value=[]):
            failures = verify_final(db_engine, "http://backend:8000")
        assert len(failures) == 1

    def test_all_three_sources_combine(self, db_engine):
        from scripts.monthly_retrain import verify_final

        with patch("scripts.monthly_retrain._verify_performance_endpoint", return_value=["a"]), \
             patch("scripts.monthly_retrain._verify_model_artifacts_coverage", return_value=["b"]), \
             patch("scripts.monthly_retrain._verify_predictions_endpoint_sample", return_value=["c"]):
            failures = verify_final(db_engine, "http://backend:8000")
        assert failures == ["a", "b", "c"]


class TestPredictionsSampleSkipsWithoutCredentials:
    def test_returns_empty_and_does_not_raise_without_env_credentials(self, db_engine, monkeypatch):
        from scripts.monthly_retrain import _verify_predictions_endpoint_sample

        monkeypatch.delenv("RETRAIN_VERIFY_EMAIL", raising=False)
        monkeypatch.delenv("RETRAIN_VERIFY_PASSWORD", raising=False)

        failures = _verify_predictions_endpoint_sample("http://backend:8000", db_engine)
        assert failures == []


class TestMainRaisesPhaseFailureOnVerifyFailures:
    """
    M2, a nivel de main(): el código REAL de main() (no una reimplementación)
    debe convertir verify_failures no vacío en PhaseFailure(phase=
    'VERIFICACION') — nunca dejar pasar a status=OK. Antes de M2, main()
    solo logueaba un WARNING y seguía con status=OK: el cron podía
    promocionar 80 modelos, no verificar nada, y mandar un Telegram verde.
    """

    def test_main_source_raises_phase_failure_on_nonempty_verify_failures(self):
        import inspect

        import scripts.monthly_retrain as m

        src = inspect.getsource(m.main)
        assert "if verify_failures:" in src, (
            "main() ya no comprueba verify_failures antes de reportar éxito."
        )
        assert 'raise PhaseFailure(\n                "VERIFICACION"' in src or (
            "raise PhaseFailure(" in src and '"VERIFICACION"' in src
        ), "main() no convierte verify_failures no vacío en PhaseFailure('VERIFICACION', ...)."
        # La rama de éxito solo debe alcanzarse DESPUÉS de esa comprobación —
        # confirmamos que la línea de log de éxito aparece después del bloque
        # if/raise (buscamos el literal exacto del log, no la subcadena
        # "status=OK" a secas, que también aparece en comentarios explicativos
        # anteriores en el propio código).
        idx_check = src.index("if verify_failures:")
        idx_ok = src.index('"[MONTHLY_RETRAIN_RESULT] status=OK')
        assert idx_ok > idx_check, (
            "El log de status=OK debe estar DESPUÉS de comprobar verify_failures, "
            "para que un fallo de verificación nunca reporte éxito."
        )
