"""
tests/test_cors_and_training.py
================================
Tests para los dos cambios de Fase 3 Paso 0:
  A) CORS configurable por ALLOWED_ORIGINS (GOTCHA-02)
  B) Feature-flag TRAINING_ENABLED para endpoints de cómputo pesado

DISEÑO:
  - Tests de CORS usan una mini-app con la misma configuración de middleware
    que api/main.py, evitando recargar el módulo (app ya inicializada).
  - Tests de TRAINING_ENABLED usan monkeypatch + el client global de TestClient,
    porque require_training_enabled() llama os.getenv() en cada request
    (no en import time).
"""

from __future__ import annotations

import os
import sys
from unittest.mock import patch

import pytest
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.testclient import TestClient

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from api.main import app

_client = TestClient(app)

# =========================================================================== #
# Helpers                                                                       #
# =========================================================================== #

def _make_cors_client(allowed_origins_env: str = "", environment: str = "production") -> TestClient:
    """
    Devuelve un TestClient con la misma configuración CORS que api/main.py
    pero inicializado con los valores deseados de ALLOWED_ORIGINS y ENVIRONMENT.
    """
    _app = FastAPI()
    _origins = [o.strip() for o in allowed_origins_env.split(",") if o.strip()]
    _is_dev = environment.strip().lower() in ("development", "dev", "local")
    _localhost_regex = r"https?://(localhost|127\.0\.0\.1):\d+" if _is_dev else None
    _app.add_middleware(
        CORSMiddleware,
        allow_origins=_origins,
        allow_origin_regex=_localhost_regex,
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    @_app.get("/ping")
    def ping():
        return {"ok": True}

    return TestClient(_app)


def _cors_headers(origin: str) -> dict:
    return {
        "Origin": origin,
        "Access-Control-Request-Method": "GET",
    }


# =========================================================================== #
# A) Tests CORS                                                                 #
# =========================================================================== #

class TestCORS:

    def test_localhost_allowed_in_development(self):
        """Con ENVIRONMENT=development, localhost:3000 pasa por el regex."""
        tc = _make_cors_client("", environment="development")
        r = tc.options("/ping", headers=_cors_headers("http://localhost:3000"))
        assert r.status_code == 200
        assert r.headers.get("access-control-allow-origin") == "http://localhost:3000"

    def test_localhost_port_variation_allowed_in_development(self):
        """Cualquier puerto en localhost/127.0.0.1 pasa (regex :\\d+) en desarrollo."""
        tc = _make_cors_client("", environment="development")
        for origin in ("http://localhost:8000", "http://127.0.0.1:3001"):
            r = tc.options("/ping", headers=_cors_headers(origin))
            assert r.headers.get("access-control-allow-origin") == origin, (
                f"Esperado CORS para {origin}"
            )

    def test_localhost_blocked_in_production_by_default(self):
        """Sin ENVIRONMENT puesta (default 'production'), localhost NO pasa — fail-closed."""
        tc = _make_cors_client("")
        r = tc.options("/ping", headers=_cors_headers("http://localhost:3000"))
        assert "access-control-allow-origin" not in r.headers

    def test_localhost_blocked_when_environment_production(self):
        """Con ENVIRONMENT=production explícito, localhost NO pasa."""
        tc = _make_cors_client("", environment="production")
        r = tc.options("/ping", headers=_cors_headers("http://localhost:3000"))
        assert "access-control-allow-origin" not in r.headers

    def test_prod_origin_allowed_when_configured(self):
        """Con ALLOWED_ORIGINS=https://stair-tfg.me ese origen recibe el header."""
        tc = _make_cors_client("https://stair-tfg.me")
        r = tc.options("/ping", headers=_cors_headers("https://stair-tfg.me"))
        assert r.status_code == 200
        assert r.headers.get("access-control-allow-origin") == "https://stair-tfg.me"

    def test_evil_origin_blocked_without_env_var(self):
        """evil.com no coincide con regex ni con lista vacía → sin header."""
        tc = _make_cors_client("")
        r = tc.options("/ping", headers=_cors_headers("https://evil.com"))
        assert "access-control-allow-origin" not in r.headers

    def test_evil_origin_blocked_even_with_prod_origin_configured(self):
        """evil.com bloqueado aunque stair-tfg.me esté en ALLOWED_ORIGINS."""
        tc = _make_cors_client("https://stair-tfg.me")
        r = tc.options("/ping", headers=_cors_headers("https://evil.com"))
        assert "access-control-allow-origin" not in r.headers

    def test_no_wildcard_without_allowed_origins(self):
        """El header nunca es '*' cuando ALLOWED_ORIGINS está vacío."""
        tc = _make_cors_client("")
        r = tc.options("/ping", headers=_cors_headers("https://random.example.com"))
        acao = r.headers.get("access-control-allow-origin", "")
        assert acao != "*"

    def test_multiple_origins_in_env_var(self):
        """ALLOWED_ORIGINS acepta lista separada por comas."""
        tc = _make_cors_client("https://stair-tfg.me, https://other.example.com")
        for origin in ("https://stair-tfg.me", "https://other.example.com"):
            r = tc.options("/ping", headers=_cors_headers(origin))
            assert r.headers.get("access-control-allow-origin") == origin, (
                f"Esperado CORS para {origin}"
            )


# =========================================================================== #
# B) Tests TRAINING_ENABLED                                                    #
# =========================================================================== #

class TestTrainingGuard:

    # ── POST /retrain ────────────────────────────────────────────────────────
    #
    # Orden real de resolución en FastAPI: los Depends() (incluida la auth)
    # se resuelven ANTES de que se ejecute el cuerpo del endpoint, que es
    # donde vive require_training_enabled(). Por tanto el orden observable
    # es: sin token → 401 (auth) → con token pero flag off → 503 (guard) →
    # con token y flag on → 202 (handler). Los tests de abajo cubren ese
    # orden explícitamente en vez de esquivarlo con auth_override en todos.

    def test_retrain_requires_auth_before_training_guard(self, monkeypatch):
        """Sin token, aunque TRAINING_ENABLED=false → 401 (auth corre antes que el guard)."""
        monkeypatch.setenv("TRAINING_ENABLED", "false")
        r = _client.post("/api/v1/models/retrain", json={
            "model_name": "ridge",
            "ticker":     "SPY",
            "granularity": "daily",
            "horizon":    5,
        })
        assert r.status_code == 401

    def test_retrain_blocked_when_false(self, monkeypatch, auth_override):
        """Con token, TRAINING_ENABLED=false → POST /retrain devuelve 503."""
        monkeypatch.setenv("TRAINING_ENABLED", "false")
        r = _client.post("/api/v1/models/retrain", json={
            "model_name": "ridge",
            "ticker":     "SPY",
            "granularity": "daily",
            "horizon":    5,
        })
        assert r.status_code == 503
        detail = r.json()["detail"]
        assert "entrenamiento" in detail.lower()
        assert "offline" in detail.lower()

    def test_retrain_blocked_when_zero(self, monkeypatch, auth_override):
        """Con token, TRAINING_ENABLED=0 → 503 (alias de false)."""
        monkeypatch.setenv("TRAINING_ENABLED", "0")
        r = _client.post("/api/v1/models/retrain", json={
            "model_name": "ridge", "ticker": "SPY",
            "granularity": "daily", "horizon": 5,
        })
        assert r.status_code == 503

    def test_retrain_not_blocked_when_true(self, monkeypatch, auth_override):
        """Con token, TRAINING_ENABLED=true → POST /retrain NO devuelve 503 ni 401."""
        monkeypatch.setenv("TRAINING_ENABLED", "true")
        r = _client.post("/api/v1/models/retrain", json={
            "model_name": "ridge", "ticker": "SPY",
            "granularity": "daily", "horizon": 5,
        })
        assert r.status_code != 503
        assert r.status_code != 401

    def test_retrain_not_blocked_by_default(self, auth_override):
        """Con token, sin env var → default 'true' → endpoint disponible."""
        # Asegurar que la var no está definida
        os.environ.pop("TRAINING_ENABLED", None)
        r = _client.post("/api/v1/models/retrain", json={
            "model_name": "ridge", "ticker": "SPY",
            "granularity": "daily", "horizon": 5,
        })
        assert r.status_code != 503
        assert r.status_code != 401

    # ── POST /optimize ───────────────────────────────────────────────────────
    # Mismo orden que /retrain: auth (Depends) antes que el guard.

    def test_optimize_requires_auth_before_training_guard(self, monkeypatch):
        """Sin token, aunque TRAINING_ENABLED=false → 401 (auth corre antes que el guard)."""
        monkeypatch.setenv("TRAINING_ENABLED", "false")
        r = _client.post("/api/v1/models/optimize", json={
            "model_name":  "xgboost",
            "granularity": "daily",
            "horizon":     5,
            "task_type":   "regression",
            "n_trials":    10,
        })
        assert r.status_code == 401

    def test_optimize_blocked_when_false(self, monkeypatch, auth_override):
        """Con token, TRAINING_ENABLED=false → POST /optimize devuelve 503."""
        monkeypatch.setenv("TRAINING_ENABLED", "false")
        r = _client.post("/api/v1/models/optimize", json={
            "model_name":  "xgboost",
            "granularity": "daily",
            "horizon":     5,
            "task_type":   "regression",
            "n_trials":    10,
        })
        assert r.status_code == 503
        detail = r.json()["detail"]
        assert "entrenamiento" in detail.lower()

    def test_optimize_not_blocked_when_true(self, monkeypatch, auth_override):
        """Con token, TRAINING_ENABLED=true → POST /optimize NO devuelve 503 por el guard.
        (Puede devolver 503 por BD no disponible en tests, pero el detail es distinto.)
        """
        monkeypatch.setenv("TRAINING_ENABLED", "true")
        r = _client.post("/api/v1/models/optimize", json={
            "model_name":  "xgboost",
            "granularity": "daily",
            "horizon":     5,
            "task_type":   "regression",
            "n_trials":    10,
        })
        assert r.status_code != 401
        # Si devuelve 503, no debe ser el mensaje del training guard
        if r.status_code == 503:
            assert "entrenamiento" not in r.json().get("detail", "").lower()

    # ── GET endpoints: NO bloqueados por el flag ──────────────────────────────

    def test_retrain_status_not_blocked(self, monkeypatch, auth_override):
        """Con token, GET /retrain/{id} no se bloquea aunque TRAINING_ENABLED=false."""
        monkeypatch.setenv("TRAINING_ENABLED", "false")
        r = _client.get("/api/v1/models/retrain/nonexistent-job-id")
        assert r.status_code == 404  # not found, pero NO 503 del guard

    def test_retrain_status_requires_auth(self):
        """Sin token, GET /retrain/{id} → 401 (no revela si el job existe)."""
        r = _client.get("/api/v1/models/retrain/nonexistent-job-id")
        assert r.status_code == 401

    def test_list_models_not_blocked(self, monkeypatch):
        """GET /models/list no se bloquea aunque TRAINING_ENABLED=false."""
        monkeypatch.setenv("TRAINING_ENABLED", "false")
        # list_models importa el registry lazily y funciona sin BD en tests
        r = _client.get("/api/v1/models/list")
        assert r.status_code == 200

    def test_health_not_blocked(self, monkeypatch):
        """GET /health no se bloquea aunque TRAINING_ENABLED=false."""
        monkeypatch.setenv("TRAINING_ENABLED", "false")
        r = _client.get("/health")
        assert r.status_code == 200

    # ── Mensaje exacto ────────────────────────────────────────────────────────

    def test_503_detail_exact_message(self, monkeypatch, auth_override):
        """Con token, el detail del 503 coincide con el mensaje acordado."""
        monkeypatch.setenv("TRAINING_ENABLED", "false")
        r = _client.post("/api/v1/models/retrain", json={
            "model_name": "ridge", "ticker": "SPY",
            "granularity": "daily", "horizon": 5,
        })
        expected = (
            "El entrenamiento de modelos está temporalmente deshabilitado por límites de "
            "capacidad de este proyecto. Los modelos se entrenan periódicamente "
            "de forma offline. Realiza tu petición de entrenamiento, se agregará a la cola y"
            "se procesará en el siguiente ciclo de entrenamiento, será usted notificado. "
        )
        assert r.json()["detail"] == expected
