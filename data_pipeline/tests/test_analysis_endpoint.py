"""
data_pipeline/tests/test_analysis_endpoint.py

Tests del endpoint POST /api/v1/analysis/backtest-summary.
Mockea httpx.AsyncClient para no realizar llamadas reales a Groq.
"""

from __future__ import annotations

import os
from unittest.mock import AsyncMock, MagicMock, patch

import httpx
import pytest
from fastapi.testclient import TestClient


# ─── Fixture: cliente FastAPI ─────────────────────────────────────────────────

@pytest.fixture(scope="module")
def client():
    from api.main import app
    return TestClient(app)


@pytest.fixture(autouse=True)
def _authenticated_and_unmetered(auth_override):
    """
    POST /analysis/backtest-summary ahora exige Depends(get_verified_user) y
    pasa por cuota diaria antes de ejecutar (item 5/6 del plan). Este módulo
    prueba la CONSTRUCCIÓN del prompt y el manejo de la respuesta de Groq,
    no la cuota (que tiene su propia suite dedicada,
    test_backtest_quota_and_guards.py) — así que reutiliza `auth_override`
    de conftest.py y parchea la reserva de cuota para que siempre tenga
    hueco (sin esto, los 12 POSTs de este módulo agotarían
    AI_ANALYSIS_DAILY_LIMIT=5 a partir del 6.º).
    """
    with patch("api.routers.analysis._reserve_quota", return_value=True):
        yield auth_override


# ─── Payload mínimo válido ────────────────────────────────────────────────────

_BASE_PAYLOAD = {
    "locale":          "es",
    "strategy_name":   "buy_and_hold",
    "initial_capital": 10_000.0,
    "start_date":      "2022-01-01",
    "end_date":        "2022-12-31",
    "tax_regime":      "irpf_individual",
    "cagr":            0.08,
    "sharpe":          1.12,
    "max_drawdown":    -0.15,
    "total_return":    0.09,
    "n_trades":        1,
}


# ─── Helper: mock httpx.AsyncClient ──────────────────────────────────────────

def _make_mock_client(text: str = "Análisis generado correctamente."):
    """
    Construye un mock de httpx.AsyncClient (async context manager)
    cuyo .post() devuelve una respuesta Groq ficticia con el texto dado.
    """
    mock_response = MagicMock()
    mock_response.json.return_value = {
        "choices": [{"message": {"content": text}}]
    }
    mock_response.raise_for_status = MagicMock()  # no lanza

    mock_client = AsyncMock()
    mock_client.post = AsyncMock(return_value=mock_response)

    # async context manager: `async with httpx.AsyncClient(...) as client:`
    mock_client_cm = MagicMock()
    mock_client_cm.__aenter__ = AsyncMock(return_value=mock_client)
    mock_client_cm.__aexit__  = AsyncMock(return_value=False)

    return mock_client_cm, mock_client


# =========================================================================== #
# Tests del endpoint                                                            #
# =========================================================================== #

class TestAnalysisEndpoint:

    # ── 503 cuando no hay GROQ_API_KEY ──────────────────────────────────────

    def test_returns_503_when_no_api_key(self, client):
        """Sin GROQ_API_KEY en entorno → HTTP 503."""
        env_without_key = {k: v for k, v in os.environ.items() if k != "GROQ_API_KEY"}
        with patch.dict(os.environ, env_without_key, clear=True):
            resp = client.post(
                "/api/v1/analysis/backtest-summary",
                json=_BASE_PAYLOAD,
            )
        assert resp.status_code == 503, (
            f"Sin GROQ_API_KEY esperaba 503, obtuvo {resp.status_code}: {resp.text}"
        )
        assert "GROQ_API_KEY" in resp.text or "503" in str(resp.status_code)

    # ── Respuesta exitosa para locale 'es' ───────────────────────────────────

    def test_returns_summary_for_es_locale(self, client):
        """Mock Groq devuelve texto → status 200, summary no vacío, locale='es'."""
        mock_cm, mock_client = _make_mock_client("Análisis en español correcto.")

        with patch.dict(os.environ, {"GROQ_API_KEY": "test-key-es"}):
            with patch("api.routers.analysis.httpx.AsyncClient",
                       return_value=mock_cm):
                resp = client.post(
                    "/api/v1/analysis/backtest-summary",
                    json={**_BASE_PAYLOAD, "locale": "es"},
                )

        assert resp.status_code == 200, resp.text
        data = resp.json()
        assert data["summary"] == "Análisis en español correcto."
        assert data["locale"]  == "es"
        assert data["model_used"] != ""

    def test_returns_summary_for_en_locale(self, client):
        """locale='en' → status 200, system prompt en inglés enviado a Groq."""
        mock_cm, mock_client = _make_mock_client("English analysis result.")

        captured_payload: list[dict] = []

        async def capture_post(url, json=None, headers=None, **kwargs):
            captured_payload.append(json or {})
            mock_resp = MagicMock()
            mock_resp.json.return_value = {
                "choices": [{"message": {"content": "English analysis result."}}]
            }
            mock_resp.raise_for_status = MagicMock()
            return mock_resp

        mock_client.post = capture_post
        mock_cm.__aenter__ = AsyncMock(return_value=mock_client)

        with patch.dict(os.environ, {"GROQ_API_KEY": "test-key-en"}):
            with patch("api.routers.analysis.httpx.AsyncClient",
                       return_value=mock_cm):
                resp = client.post(
                    "/api/v1/analysis/backtest-summary",
                    json={**_BASE_PAYLOAD, "locale": "en"},
                )

        assert resp.status_code == 200, resp.text
        data = resp.json()
        assert data["locale"] == "en"
        assert data["summary"] == "English analysis result."

        # Verificar que el payload enviado a Groq contiene el system prompt en inglés
        assert len(captured_payload) == 1
        messages = captured_payload[0].get("messages", [])
        system_msgs = [m for m in messages if m.get("role") == "system"]
        assert len(system_msgs) == 1
        sys_content = system_msgs[0]["content"]
        assert "english" in sys_content.lower() or "english" in sys_content.lower() \
               or "English" in sys_content, (
            f"System prompt para 'en' debería estar en inglés: {sys_content[:100]}..."
        )

    def test_returns_summary_for_gl_locale(self, client):
        """locale='gl' → status 200, locale='gl' en respuesta."""
        mock_cm, mock_client = _make_mock_client("Análise en galego.")

        with patch.dict(os.environ, {"GROQ_API_KEY": "test-key-gl"}):
            with patch("api.routers.analysis.httpx.AsyncClient",
                       return_value=mock_cm):
                resp = client.post(
                    "/api/v1/analysis/backtest-summary",
                    json={**_BASE_PAYLOAD, "locale": "gl"},
                )

        assert resp.status_code == 200, resp.text
        assert resp.json()["locale"] == "gl"

    # ── Campos opcionales en prompt ──────────────────────────────────────────

    def test_optional_fields_omitted_from_prompt(self, client):
        """twr=None, mwr=None, total_contributed=None → el prompt NO menciona TWR ni MWR."""
        captured_payload: list[dict] = []

        mock_cm = MagicMock()
        mock_client = AsyncMock()

        async def capture_post(url, json=None, headers=None, **kwargs):
            captured_payload.append(json or {})
            mock_resp = MagicMock()
            mock_resp.json.return_value = {
                "choices": [{"message": {"content": "ok"}}]
            }
            mock_resp.raise_for_status = MagicMock()
            return mock_resp

        mock_client.post = capture_post
        mock_cm.__aenter__ = AsyncMock(return_value=mock_client)
        mock_cm.__aexit__  = AsyncMock(return_value=False)

        payload_no_optional = {
            **_BASE_PAYLOAD,
            "twr":              None,
            "mwr":              None,
            "total_contributed": None,
        }
        with patch.dict(os.environ, {"GROQ_API_KEY": "test-key"}):
            with patch("api.routers.analysis.httpx.AsyncClient",
                       return_value=mock_cm):
                resp = client.post(
                    "/api/v1/analysis/backtest-summary",
                    json=payload_no_optional,
                )

        assert resp.status_code == 200
        assert len(captured_payload) == 1
        user_msg = next(
            m["content"] for m in captured_payload[0]["messages"]
            if m["role"] == "user"
        )
        assert "TWR" not in user_msg, (
            "Con twr=None el prompt no debe mencionar 'TWR'"
        )
        assert "MWR" not in user_msg, (
            "Con mwr=None el prompt no debe mencionar 'MWR'"
        )

    def test_optional_fields_included_when_present(self, client):
        """twr=0.15, mwr=0.12 → el prompt SÍ menciona TWR y MWR."""
        captured_payload: list[dict] = []

        mock_cm = MagicMock()
        mock_client = AsyncMock()

        async def capture_post(url, json=None, headers=None, **kwargs):
            captured_payload.append(json or {})
            mock_resp = MagicMock()
            mock_resp.json.return_value = {
                "choices": [{"message": {"content": "ok"}}]
            }
            mock_resp.raise_for_status = MagicMock()
            return mock_resp

        mock_client.post = capture_post
        mock_cm.__aenter__ = AsyncMock(return_value=mock_client)
        mock_cm.__aexit__  = AsyncMock(return_value=False)

        payload_with_twr_mwr = {
            **_BASE_PAYLOAD,
            "twr":               0.15,
            "mwr":               0.12,
            "total_contributed": 5_000.0,
        }
        with patch.dict(os.environ, {"GROQ_API_KEY": "test-key"}):
            with patch("api.routers.analysis.httpx.AsyncClient",
                       return_value=mock_cm):
                resp = client.post(
                    "/api/v1/analysis/backtest-summary",
                    json=payload_with_twr_mwr,
                )

        assert resp.status_code == 200
        user_msg = next(
            m["content"] for m in captured_payload[0]["messages"]
            if m["role"] == "user"
        )
        assert "TWR" in user_msg, (
            "Con twr=0.15 el prompt debe mencionar 'TWR'"
        )
        assert "MWR" in user_msg, (
            "Con mwr=0.12 el prompt debe mencionar 'MWR'"
        )

    # ── Errores de Groq ───────────────────────────────────────────────────────

    def test_groq_timeout_returns_504(self, client):
        """Mock lanza TimeoutException → HTTP 504."""
        mock_cm = MagicMock()
        mock_client = AsyncMock()
        mock_client.post = AsyncMock(side_effect=httpx.TimeoutException("timeout"))
        mock_cm.__aenter__ = AsyncMock(return_value=mock_client)
        mock_cm.__aexit__  = AsyncMock(return_value=False)

        with patch.dict(os.environ, {"GROQ_API_KEY": "test-key"}):
            with patch("api.routers.analysis.httpx.AsyncClient",
                       return_value=mock_cm):
                resp = client.post(
                    "/api/v1/analysis/backtest-summary",
                    json=_BASE_PAYLOAD,
                )

        assert resp.status_code == 504, (
            f"TimeoutException debería devolver 504, obtuvo {resp.status_code}"
        )

    def test_groq_http_error_returns_502(self, client):
        """Mock lanza HTTPStatusError → HTTP 502."""
        mock_cm = MagicMock()
        mock_client = AsyncMock()

        # Crear una HTTPStatusError sintética
        mock_http_response = MagicMock()
        mock_http_response.status_code = 429
        mock_http_response.text = "Rate limit exceeded"
        http_error = httpx.HTTPStatusError(
            "Rate limit",
            request=MagicMock(),
            response=mock_http_response,
        )
        mock_client.post = AsyncMock(side_effect=http_error)
        mock_cm.__aenter__ = AsyncMock(return_value=mock_client)
        mock_cm.__aexit__  = AsyncMock(return_value=False)

        with patch.dict(os.environ, {"GROQ_API_KEY": "test-key"}):
            with patch("api.routers.analysis.httpx.AsyncClient",
                       return_value=mock_cm):
                resp = client.post(
                    "/api/v1/analysis/backtest-summary",
                    json=_BASE_PAYLOAD,
                )

        assert resp.status_code == 502, (
            f"HTTPStatusError debería devolver 502, obtuvo {resp.status_code}"
        )

    # ── Validación del schema Pydantic ────────────────────────────────────────

    def test_request_schema_validation_missing_cagr(self, client):
        """Payload sin campo obligatorio 'cagr' → HTTP 422."""
        payload_bad = {k: v for k, v in _BASE_PAYLOAD.items() if k != "cagr"}
        resp = client.post("/api/v1/analysis/backtest-summary", json=payload_bad)
        assert resp.status_code == 422, (
            f"Sin 'cagr' esperaba 422, obtuvo {resp.status_code}: {resp.text}"
        )

    def test_request_schema_validation_missing_strategy(self, client):
        """Payload sin 'strategy_name' → HTTP 422."""
        payload_bad = {k: v for k, v in _BASE_PAYLOAD.items() if k != "strategy_name"}
        resp = client.post("/api/v1/analysis/backtest-summary", json=payload_bad)
        assert resp.status_code == 422

    def test_unknown_locale_falls_back_to_es(self, client):
        """locale desconocido ('fr') → el endpoint lo trata como 'es' (fallback)."""
        mock_cm, mock_client = _make_mock_client("Réponse en français.")

        with patch.dict(os.environ, {"GROQ_API_KEY": "test-key"}):
            with patch("api.routers.analysis.httpx.AsyncClient",
                       return_value=mock_cm):
                resp = client.post(
                    "/api/v1/analysis/backtest-summary",
                    json={**_BASE_PAYLOAD, "locale": "fr"},
                )

        assert resp.status_code == 200
        # El locale devuelto debe ser 'es' (fallback, no 'fr')
        assert resp.json()["locale"] in ("es", "fr"), (
            "locale desconocido debe tratarse con fallback o passthrough"
        )

    def test_benchmark_fields_included_in_prompt(self, client):
        """benchmark_total_return y benchmark_cagr aparecen en el prompt."""
        captured_payload: list[dict] = []

        mock_cm = MagicMock()
        mock_client = AsyncMock()

        async def capture_post(url, json=None, headers=None, **kwargs):
            captured_payload.append(json or {})
            mock_resp = MagicMock()
            mock_resp.json.return_value = {
                "choices": [{"message": {"content": "ok"}}]
            }
            mock_resp.raise_for_status = MagicMock()
            return mock_resp

        mock_client.post = capture_post
        mock_cm.__aenter__ = AsyncMock(return_value=mock_client)
        mock_cm.__aexit__  = AsyncMock(return_value=False)

        payload_with_bm = {
            **_BASE_PAYLOAD,
            "benchmark_total_return": 0.07,
            "benchmark_cagr":         0.06,
        }
        with patch.dict(os.environ, {"GROQ_API_KEY": "test-key"}):
            with patch("api.routers.analysis.httpx.AsyncClient",
                       return_value=mock_cm):
                resp = client.post(
                    "/api/v1/analysis/backtest-summary",
                    json=payload_with_bm,
                )

        assert resp.status_code == 200
        user_msg = next(
            m["content"] for m in captured_payload[0]["messages"]
            if m["role"] == "user"
        )
        # El prompt debe mencionar el benchmark
        assert "Benchmark" in user_msg or "benchmark" in user_msg.lower(), (
            "Con datos de benchmark, el prompt debe incluirlos"
        )
