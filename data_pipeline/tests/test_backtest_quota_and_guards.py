"""
data_pipeline/tests/test_backtest_quota_and_guards.py
=========================================================
Tests de integración para los guardas añadidos a POST /backtest/run y
POST /analysis/backtest-summary (items 5-7 del plan de implementación
"IMPLEMENTACION BACKEND TANDA 1"):

  - Autenticación (Depends(get_verified_user)): 401 sin token, 403 con
    usuario no verificado, en ambos endpoints.
  - Cuota diaria por usuario (api/quota_db.py, migración
    046_endpoint_quota.sql): límite, cambio de día UTC, y una prueba de
    concurrencia REAL (limit+5 reservas simultáneas con exactamente
    `limit` éxitos) contra la sentencia atómica INSERT ... ON CONFLICT DO
    UPDATE ... WHERE count < limit RETURNING count.
  - Hueco de concurrencia de POST /backtest/run (api/backtest_concurrency.py):
    con el lock ya sostenido por otra ejecución (simulada tomándolo
    directamente, mismo patrón que data_pipeline/tests/test_monthly_retrain_lock.py),
    un segundo backtest recibe 429 reason='busy' sin consumir cuota.

Requiere un Postgres real en DATABASE_URL (default de conftest.py:
"postgresql:///market_data"). Los tests de cuota/lock se omiten
(pytest.skip) si no hay conexión — mismo patrón que test_monthly_retrain_lock.py.
"""

from __future__ import annotations

import os
import threading
from contextlib import contextmanager
from datetime import date
from unittest.mock import patch

import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient
from sqlalchemy import create_engine, text

from api.main import app

client = TestClient(app)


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


@contextmanager
def _fake_slot():
    """Simula try_acquire_slot() concediendo siempre el hueco de concurrencia."""
    yield object()


_BACKTEST_PAYLOAD = {
    "ticker":          "SPY",
    "start_date":      "2022-01-01",
    "end_date":        "2022-12-31",
    "initial_capital": 10000,
    "strategy_name":   "buy_and_hold",
    "tax_regime":      "irpf_individual",
}

_ANALYSIS_PAYLOAD = {
    "locale":          "es",
    "strategy_name":   "buy_and_hold",
    "initial_capital": 10000.0,
    "start_date":      "2022-01-01",
    "end_date":        "2022-12-31",
    "tax_regime":      "irpf_individual",
    # cagr y total_return coherentes con ~1 año sin aportaciones (item 6,
    # tanda backend 2: el endpoint valida esta coherencia antes de
    # reservar cuota) -- de lo contrario los tests de este módulo que NO
    # prueban la validación de métricas (auth, cuota) recibirían 422 en
    # vez del código que están verificando.
    "cagr":            0.1,
    "sharpe":          1.0,
    "max_drawdown":    -0.1,
    "total_return":    0.1,
    "n_trades":        1,
}


@pytest.fixture(scope="module")
def mock_spy_prices():
    rng = np.random.default_rng(42)
    dates = pd.bdate_range("2020-01-02", "2024-12-31", freq="B")
    prices = 300.0 + np.cumsum(rng.normal(0.05, 0.8, len(dates)))
    return pd.Series(prices.astype(float), index=pd.DatetimeIndex(dates), name="SPY")


@pytest.fixture(autouse=True)
def _patch_load_prices(mock_spy_prices):
    """Evita depender de market_features real para los pocos tests de este
    módulo que sí llegan a ejecutar un backtest completo (200)."""
    with patch("api.routers.backtest._load_prices", return_value=mock_spy_prices):
        yield


# =========================================================================== #
# Autenticación — 401 sin token, 403 sin verificar, en ambos endpoints         #
# =========================================================================== #

UNVERIFIED_USER = {
    "id":            987654321,
    "email":         "unverified-guard-test@example.com",
    "password_hash": "x",
    "is_active":     True,
    "is_verified":   False,
    "created_at":    None,
}


@pytest.fixture
def unverified_auth_override():
    """Mismo mecanismo que `auth_override` de conftest.py, pero con
    is_verified=False, para probar el gate get_verified_user sin tocar el
    FAKE_USER compartido (que el resto de la suite asume verificado)."""
    from api.auth.dependencies import get_current_user

    app.dependency_overrides[get_current_user] = lambda: UNVERIFIED_USER
    try:
        yield UNVERIFIED_USER
    finally:
        app.dependency_overrides.pop(get_current_user, None)


class TestAuthGuards:
    """Regresión: si alguien quita Depends(get_verified_user) de alguno de
    estos dos endpoints por accidente, estos tests lo detectan."""

    def test_backtest_run_without_token_returns_401(self):
        resp = client.post("/api/v1/backtest/run", json=_BACKTEST_PAYLOAD)
        assert resp.status_code == 401

    def test_analysis_backtest_summary_without_token_returns_401(self):
        resp = client.post("/api/v1/analysis/backtest-summary", json=_ANALYSIS_PAYLOAD)
        assert resp.status_code == 401

    def test_backtest_run_unverified_user_returns_403(self, unverified_auth_override):
        resp = client.post("/api/v1/backtest/run", json=_BACKTEST_PAYLOAD)
        assert resp.status_code == 403
        assert resp.json()["detail"]["error"] == "email_not_verified"

    def test_analysis_backtest_summary_unverified_user_returns_403(self, unverified_auth_override):
        resp = client.post("/api/v1/analysis/backtest-summary", json=_ANALYSIS_PAYLOAD)
        assert resp.status_code == 403
        assert resp.json()["detail"]["error"] == "email_not_verified"


# =========================================================================== #
# Cuota diaria — api/quota_db.py::reserve()                                    #
# =========================================================================== #

class TestQuotaReserve:
    """Prueba directamente api.quota_db.reserve() contra Postgres real: el
    mecanismo que ambos endpoints usan para limitar ejecuciones/día."""

    ENDPOINT = "__test_quota__"
    USER_ID  = 1  # testuser@stair.dev — ya existe en la BD local (ver conftest.py)

    def _cleanup(self, db_engine):
        with db_engine.begin() as conn:
            conn.execute(
                text("DELETE FROM endpoint_quota WHERE user_id = :uid AND endpoint = :ep"),
                {"uid": self.USER_ID, "ep": self.ENDPOINT},
            )

    def test_limit_reached_returns_false_without_overincrementing(self, db_engine):
        from api.quota_db import reserve

        self._cleanup(db_engine)
        try:
            results = [reserve(self.USER_ID, self.ENDPOINT, limit=3) for _ in range(5)]
            assert results == [True, True, True, False, False], results

            with db_engine.connect() as conn:
                count = conn.execute(
                    text(
                        "SELECT count FROM endpoint_quota "
                        "WHERE user_id = :uid AND endpoint = :ep"
                    ),
                    {"uid": self.USER_ID, "ep": self.ENDPOINT},
                ).scalar()
            assert count == 3, (
                f"El contador no debe superar el límite aunque se llame más "
                f"veces tras agotarlo, obtuvo count={count}"
            )
        finally:
            self._cleanup(db_engine)

    def test_day_change_resets_quota(self, db_engine):
        """Cambiar el día UTC (today_utc) debe resetear el contador — la
        fila vieja queda intacta (se purga por antigüedad, no al instante),
        pero una quota_date nueva empieza en 0."""
        from api.quota_db import reserve

        self._cleanup(db_engine)
        today    = date(2024, 6, 15)
        tomorrow = date(2024, 6, 16)
        try:
            with patch("api.quota_db.today_utc", return_value=today):
                assert reserve(self.USER_ID, self.ENDPOINT, limit=1) is True
                assert reserve(self.USER_ID, self.ENDPOINT, limit=1) is False, (
                    "Cuota agotada para 'today' — la 2ª reserva debe fallar"
                )
            with patch("api.quota_db.today_utc", return_value=tomorrow):
                assert reserve(self.USER_ID, self.ENDPOINT, limit=1) is True, (
                    "Al cambiar de día UTC la cuota debe resetearse a 0"
                )
        finally:
            with db_engine.begin() as conn:
                conn.execute(
                    text(
                        "DELETE FROM endpoint_quota WHERE user_id = :uid "
                        "AND endpoint = :ep AND quota_date IN (:d1, :d2)"
                    ),
                    {"uid": self.USER_ID, "ep": self.ENDPOINT, "d1": today, "d2": tomorrow},
                )

    def test_concurrent_reservations_exact_limit_successes(self, db_engine):
        """
        limit+5 reservas SIMULTÁNEAS reales (hilos de verdad, cada uno
        llamando a reserve() con su propia conexión, vía el engine del
        módulo) deben dar EXACTAMENTE `limit` éxitos — prueba de que
        INSERT ... ON CONFLICT DO UPDATE ... WHERE count < limit RETURNING
        count no permite una carrera que sobrepase el límite.
        """
        from api.quota_db import reserve

        self._cleanup(db_engine)
        limit    = 5
        n_calls  = limit + 5
        results: list = [None] * n_calls

        def _call(i: int) -> None:
            results[i] = reserve(self.USER_ID, self.ENDPOINT, limit=limit)

        threads = [threading.Thread(target=_call, args=(i,)) for i in range(n_calls)]
        try:
            for t in threads:
                t.start()
            for t in threads:
                t.join(timeout=30)

            assert all(r is not None for r in results), "Algún hilo no completó a tiempo"
            n_success = sum(1 for r in results if r is True)
            n_fail    = sum(1 for r in results if r is False)
            assert n_success == limit, (
                f"Esperaba exactamente {limit} éxitos con {n_calls} reservas "
                f"simultáneas, obtuvo {n_success}: {results}"
            )
            assert n_fail == n_calls - limit
        finally:
            self._cleanup(db_engine)


class TestBacktestRunQuotaWiring:
    """El endpoint POST /backtest/run debe traducir una cuota agotada al
    429 con el detail/Retry-After exactos que pide el plan."""

    def test_daily_quota_exceeded_returns_429_with_retry_after(self, auth_override):
        with patch("api.routers.backtest.try_acquire_slot", side_effect=_fake_slot), \
             patch("api.routers.backtest._reserve_quota", return_value=False), \
             patch("api.routers.backtest.seconds_until_midnight_utc", return_value=123):
            resp = client.post("/api/v1/backtest/run", json=_BACKTEST_PAYLOAD)

        assert resp.status_code == 429, resp.text
        assert resp.headers["Retry-After"] == "123"
        detail = resp.json()["detail"]
        assert detail["error"] == "rate_limit_exceeded"
        assert detail["reason"] == "daily_quota_exceeded"
        assert detail["endpoint"] == "backtest_run"
        assert detail["retry_after_sec"] == 123


class TestAnalysisBacktestSummaryMetricsValidation:
    """
    Item 6 (tanda backend 2): POST /analysis/backtest-summary valida la
    coherencia de las métricas ANTES de reservar cuota -- un payload con
    métricas rotas debe recibir 422 {"error":"inconsistent_metrics",...}
    sin consumir cuota ni llamar a Groq.
    """

    def test_alpha_out_of_range_returns_422_without_reserving_quota(self, auth_override):
        payload = {
            **_ANALYSIS_PAYLOAD,
            "total_return":           4.784475,      # como en la evidencia real
            "benchmark_total_return": 1341.744805,    # alpha ≈ -1336.96, >>5
        }
        with patch("api.routers.analysis._reserve_quota") as mock_reserve:
            resp = client.post("/api/v1/analysis/backtest-summary", json=payload)
        assert resp.status_code == 422, resp.text
        detail = resp.json()["detail"]
        assert detail["error"] == "inconsistent_metrics"
        assert any("alpha" in c for c in detail["checks"])
        mock_reserve.assert_not_called()

    def test_cagr_incoherent_with_total_return_returns_422(self, auth_override):
        """Sin aportaciones: 1 año, cagr=5% implica total_return≈5%, no 50%."""
        payload = {
            **_ANALYSIS_PAYLOAD,
            "start_date":   "2022-01-01",
            "end_date":     "2023-01-01",
            "cagr":         0.05,
            "total_return": 0.50,
        }
        with patch("api.routers.analysis._reserve_quota") as mock_reserve:
            resp = client.post("/api/v1/analysis/backtest-summary", json=payload)
        assert resp.status_code == 422, resp.text
        detail = resp.json()["detail"]
        assert detail["error"] == "inconsistent_metrics"
        assert any("cagr" in c for c in detail["checks"])
        mock_reserve.assert_not_called()

    def test_cagr_check_skipped_with_contributions(self, auth_override):
        """Con aportaciones, cagr/total_return no siguen (1+cagr)**años -- no debe fallar por eso."""
        payload = {
            **_ANALYSIS_PAYLOAD,
            "start_date":        "2022-01-01",
            "end_date":          "2023-01-01",
            "cagr":              0.05,
            "total_return":      0.50,
            "total_contributed": 5000.0,
        }
        with patch("api.routers.analysis._reserve_quota", return_value=True):
            resp = client.post("/api/v1/analysis/backtest-summary", json=payload)
        assert resp.status_code != 422, resp.text

    def test_mwr_not_finite_returns_422(self, auth_override):
        """
        float('inf') no es serializable por el encoder JSON estricto de
        httpx (ValueError antes de enviar la request) -- se serializa a
        mano con json.dumps(allow_nan=True), que Python acepta aunque no
        sea JSON estrictamente válido (mismo permisivo que usa FastAPI/
        Starlette al parsear con el json estándar de la stdlib).
        """
        import json as _json
        payload = {**_ANALYSIS_PAYLOAD, "mwr": float("inf")}
        body = _json.dumps(payload, allow_nan=True)
        with patch("api.routers.analysis._reserve_quota") as mock_reserve:
            resp = client.post(
                "/api/v1/analysis/backtest-summary",
                content=body,
                headers={"Content-Type": "application/json"},
            )
        assert resp.status_code == 422, resp.text
        detail = resp.json()["detail"]
        assert detail["error"] == "inconsistent_metrics"
        assert any("mwr" in c for c in detail["checks"])
        mock_reserve.assert_not_called()

    def test_consistent_metrics_pass_validation(self, auth_override):
        """Métricas coherentes no deben bloquearse en el check de item 6."""
        payload = {
            **_ANALYSIS_PAYLOAD,
            "start_date":   "2022-01-01",
            "end_date":     "2023-01-01",
            "cagr":         0.10,
            "total_return": 0.10,
        }
        with patch("api.routers.analysis._reserve_quota", return_value=True):
            resp = client.post("/api/v1/analysis/backtest-summary", json=payload)
        assert resp.status_code != 422, resp.text


class TestAnalysisBacktestSummaryQuotaWiring:
    """Mismo contrato de 429 para POST /analysis/backtest-summary — sin
    hueco de concurrencia (item 7 solo aplica a /backtest/run)."""

    def test_daily_quota_exceeded_returns_429_with_retry_after(self, auth_override):
        with patch("api.routers.analysis._reserve_quota", return_value=False), \
             patch("api.routers.analysis.seconds_until_midnight_utc", return_value=456):
            resp = client.post("/api/v1/analysis/backtest-summary", json=_ANALYSIS_PAYLOAD)

        assert resp.status_code == 429, resp.text
        assert resp.headers["Retry-After"] == "456"
        detail = resp.json()["detail"]
        assert detail["error"] == "rate_limit_exceeded"
        assert detail["reason"] == "daily_quota_exceeded"
        assert detail["endpoint"] == "ai_analysis"
        assert detail["retry_after_sec"] == 456


class TestBacktestRunQuotaRefundOn5xx:
    """
    Item 7 (tanda backend 2): si _execute_backtest termina en 5xx, la
    unidad de cuota ya reservada se devuelve (UPDATE count = count - 1,
    sin bajar de 0).
    """

    def test_5xx_from_execute_backtest_releases_quota(self, auth_override):
        from fastapi import HTTPException

        with patch("api.routers.backtest.try_acquire_slot", side_effect=_fake_slot), \
             patch("api.routers.backtest._reserve_quota", return_value=True), \
             patch("api.routers.backtest._release_quota") as mock_release, \
             patch(
                 "api.routers.backtest._execute_backtest",
                 side_effect=HTTPException(status_code=500, detail="boom"),
             ):
            resp = client.post(
                "/api/v1/backtest/run", json=_BACKTEST_PAYLOAD,
            )

        assert resp.status_code == 500, resp.text
        mock_release.assert_called_once_with(1, "backtest_run")

    def test_unhandled_exception_also_releases_quota(self, auth_override):
        with patch("api.routers.backtest.try_acquire_slot", side_effect=_fake_slot), \
             patch("api.routers.backtest._reserve_quota", return_value=True), \
             patch("api.routers.backtest._release_quota") as mock_release, \
             patch(
                 "api.routers.backtest._execute_backtest",
                 side_effect=RuntimeError("unexpected boom"),
             ):
            with pytest.raises(RuntimeError):
                client.post("/api/v1/backtest/run", json=_BACKTEST_PAYLOAD)

        mock_release.assert_called_once_with(1, "backtest_run")

    def test_4xx_from_execute_backtest_does_not_release_quota(self, auth_override):
        """Un 4xx es un uso real (petición mal formada) -- sí debe consumir cuota."""
        from fastapi import HTTPException

        with patch("api.routers.backtest.try_acquire_slot", side_effect=_fake_slot), \
             patch("api.routers.backtest._reserve_quota", return_value=True), \
             patch("api.routers.backtest._release_quota") as mock_release, \
             patch(
                 "api.routers.backtest._execute_backtest",
                 side_effect=HTTPException(status_code=422, detail="bad params"),
             ):
            resp = client.post("/api/v1/backtest/run", json=_BACKTEST_PAYLOAD)

        assert resp.status_code == 422, resp.text
        mock_release.assert_not_called()

    def test_quota_release_updates_real_row(self, db_engine, auth_override):
        """Prueba de extremo a extremo contra Postgres real: reserve() sube
        el contador, release() lo baja exactamente en 1."""
        from api.quota_db import reserve, release

        endpoint = "__test_quota_release__"
        user_id = 1
        with db_engine.begin() as conn:
            conn.execute(
                text("DELETE FROM endpoint_quota WHERE user_id = :uid AND endpoint = :ep"),
                {"uid": user_id, "ep": endpoint},
            )
        try:
            assert reserve(user_id, endpoint, limit=10) is True
            assert reserve(user_id, endpoint, limit=10) is True
            with db_engine.connect() as conn:
                count = conn.execute(
                    text("SELECT count FROM endpoint_quota WHERE user_id=:uid AND endpoint=:ep"),
                    {"uid": user_id, "ep": endpoint},
                ).scalar()
            assert count == 2

            release(user_id, endpoint)
            with db_engine.connect() as conn:
                count = conn.execute(
                    text("SELECT count FROM endpoint_quota WHERE user_id=:uid AND endpoint=:ep"),
                    {"uid": user_id, "ep": endpoint},
                ).scalar()
            assert count == 1

            # Nunca baja de 0.
            release(user_id, endpoint)
            release(user_id, endpoint)
            with db_engine.connect() as conn:
                count = conn.execute(
                    text("SELECT count FROM endpoint_quota WHERE user_id=:uid AND endpoint=:ep"),
                    {"uid": user_id, "ep": endpoint},
                ).scalar()
            assert count == 0
        finally:
            with db_engine.begin() as conn:
                conn.execute(
                    text("DELETE FROM endpoint_quota WHERE user_id = :uid AND endpoint = :ep"),
                    {"uid": user_id, "ep": endpoint},
                )


# =========================================================================== #
# Hueco de concurrencia — solo POST /backtest/run                              #
# =========================================================================== #

class TestBacktestRunConcurrency:
    """
    Con el hueco de concurrencia ya ocupado por otra ejecución (simulado
    tomando el advisory lock directamente, sobre una conexión dedicada —
    igual que hace try_acquire_slot() y el mismo patrón que
    test_monthly_retrain_lock.py usa para probar scripts/retrain_lock.py),
    un segundo POST /backtest/run debe recibir 429 reason='busy' SIN
    consumir cuota (orden: hueco -> cuota, ver item 7).
    """

    def test_second_concurrent_backtest_receives_busy_without_consuming_quota(
        self, db_engine, auth_override
    ):
        from api.backtest_concurrency import BACKTEST_LOCK_CLASSID, MAX_CONCURRENT_BACKTESTS

        assert MAX_CONCURRENT_BACKTESTS == 1, (
            "Este test asume el default de 1 slot; si MAX_CONCURRENT_BACKTESTS "
            "se cambia en el entorno de test, hay que tomar tantos slots como "
            "indique la variable para simular 'todos los huecos ocupados'."
        )

        holder_conn = db_engine.connect()
        try:
            got = holder_conn.execute(
                text("SELECT pg_try_advisory_lock(:c, :o)"),
                {"c": BACKTEST_LOCK_CLASSID, "o": 1},
            ).scalar()
            assert got is True, "No se pudo tomar el lock para simular el backtest en curso"

            with patch("api.routers.backtest._reserve_quota") as mock_reserve:
                resp = client.post("/api/v1/backtest/run", json=_BACKTEST_PAYLOAD)

            assert resp.status_code == 429, resp.text
            assert resp.headers["Retry-After"] == "30"
            detail = resp.json()["detail"]
            assert detail["error"] == "rate_limit_exceeded"
            assert detail["reason"] == "busy"
            mock_reserve.assert_not_called()
        finally:
            holder_conn.execute(
                text("SELECT pg_advisory_unlock(:c, :o)"),
                {"c": BACKTEST_LOCK_CLASSID, "o": 1},
            )
            holder_conn.close()

    def test_slot_free_again_after_release(self, db_engine, auth_override):
        """Tras liberar el lock (caso anterior), un backtest normal debe
        completarse con 200 — el slot no queda huérfano ni bloqueado."""
        with patch("api.routers.backtest._reserve_quota", return_value=True):
            resp = client.post("/api/v1/backtest/run", json=_BACKTEST_PAYLOAD)
        assert resp.status_code == 200, resp.text
