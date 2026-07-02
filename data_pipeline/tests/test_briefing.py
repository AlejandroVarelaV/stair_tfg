"""
data_pipeline/tests/test_briefing.py
=====================================
Tests del módulo data_pipeline/tasks/briefing.py.

Marcadores:
  @pytest.mark.slow  — tests que crean una BD PostgreSQL real
  (sin marca)        — tests que mockean httpx; no tocan red ni BD

No importa nada de api/.
"""
from __future__ import annotations

import subprocess
import uuid
from unittest.mock import MagicMock, patch

import httpx
import pytest

from data_pipeline.tasks.briefing import (
    BriefingResult,
    GROQ_MODEL,
    build_briefing_from_headlines,
    sentiment_label,
    write_briefing_cache,
    read_cached_briefing,
)

# ── DDL mínimo para test_write_briefing_cache_do_nothing ─────────────────────
_BRIEFING_TABLE_DDL = """
CREATE TABLE IF NOT EXISTS public.daily_briefing (
    briefing_date     DATE        NOT NULL,
    ticker            VARCHAR(20) NOT NULL,
    locale            VARCHAR(5)  NOT NULL DEFAULT 'es',
    content           TEXT        NOT NULL,
    sentiment_summary VARCHAR(20) NOT NULL,
    highlights        JSONB       NOT NULL DEFAULT '[]',
    generated_at      TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    PRIMARY KEY (briefing_date, ticker, locale)
);
"""


# ── Fixture de BD desechable (solo para tests @slow) ─────────────────────────

@pytest.fixture()
def briefing_db():
    """Crea una BD con la tabla daily_briefing; la elimina en teardown."""
    dbname = f"briefing_test_{uuid.uuid4().hex[:8]}"
    subprocess.run(["createdb", dbname], check=True)
    import psycopg2
    conn = psycopg2.connect(f"postgresql:///{dbname}")
    conn.autocommit = True
    try:
        with conn.cursor() as cur:
            cur.execute(_BRIEFING_TABLE_DDL)
    finally:
        conn.close()
    url = f"postgresql:///{dbname}"
    try:
        yield url
    finally:
        subprocess.run(["dropdb", "--if-exists", dbname], check=False)


# ─────────────────────────────────────────────────────────────────────────────
# 1. sentiment_label — umbrales exactos
# ─────────────────────────────────────────────────────────────────────────────

class TestSentimentLabel:
    def test_positive_at_boundary(self):
        assert sentiment_label(0.15) == "positive"

    def test_positive_above_boundary(self):
        assert sentiment_label(0.16) == "positive"

    def test_negative_at_boundary(self):
        assert sentiment_label(-0.15) == "negative"

    def test_negative_below_boundary(self):
        assert sentiment_label(-0.16) == "negative"

    def test_neutral_just_below_positive(self):
        assert sentiment_label(0.14) == "neutral"

    def test_neutral_just_above_negative(self):
        assert sentiment_label(-0.14) == "neutral"

    def test_neutral_zero(self):
        assert sentiment_label(0.0) == "neutral"


# ─────────────────────────────────────────────────────────────────────────────
# 2. build_briefing_from_headlines — Groq mockeado
# ─────────────────────────────────────────────────────────────────────────────

def _mock_httpx_client(fake_text: str):
    """Devuelve un context-manager mock de httpx.Client que responde fake_text."""
    fake_response = MagicMock()
    fake_response.raise_for_status = MagicMock()  # no-op
    fake_response.json.return_value = {
        "choices": [{"message": {"content": fake_text}}]
    }

    captured: dict = {}

    def _post(url, json=None, headers=None):
        captured["payload"] = json
        return fake_response

    mock_client = MagicMock()
    mock_client.__enter__ = MagicMock(return_value=mock_client)
    mock_client.__exit__ = MagicMock(return_value=False)
    mock_client.post.side_effect = _post

    return mock_client, captured


def test_build_briefing_calls_groq_mocked(monkeypatch):
    """Con Groq mockeado: BriefingResult correcto y se usó GROQ_MODEL."""
    monkeypatch.setenv("GROQ_API_KEY", "test-key-fake")

    mock_client, captured = _mock_httpx_client("El mercado sube con fuerza hoy.")

    headlines = ["H1", "H2", "H3", "H4"]
    avg_score = 0.3  # → positive

    with patch("httpx.Client", return_value=mock_client):
        result = build_briefing_from_headlines("SPY", headlines, avg_score, "es")

    assert result.content == "El mercado sube con fuerza hoy."
    assert result.sentiment_summary == "positive"
    assert result.highlights == ["H1", "H2", "H3"]
    assert result.generated_at != ""

    assert captured["payload"]["model"] == GROQ_MODEL


# ─────────────────────────────────────────────────────────────────────────────
# 3. build_briefing_from_headlines — GROQ_API_KEY ausente
# ─────────────────────────────────────────────────────────────────────────────

def test_build_briefing_missing_key_raises(monkeypatch):
    """Sin GROQ_API_KEY: Groq devuelve 401 → httpx.HTTPStatusError (→ HTTP 503)."""
    monkeypatch.delenv("GROQ_API_KEY", raising=False)

    mock_response = MagicMock()
    mock_response.status_code = 401
    mock_response.raise_for_status.side_effect = httpx.HTTPStatusError(
        "401 Unauthorized",
        request=MagicMock(),
        response=mock_response,
    )

    mock_client = MagicMock()
    mock_client.__enter__ = MagicMock(return_value=mock_client)
    mock_client.__exit__ = MagicMock(return_value=False)
    mock_client.post.return_value = mock_response

    with patch("httpx.Client", return_value=mock_client):
        with pytest.raises(httpx.HTTPStatusError):
            build_briefing_from_headlines("SPY", ["headline 1"], 0.1, "es")


# ─────────────────────────────────────────────────────────────────────────────
# 4. write_briefing_cache — DO NOTHING semántico
# ─────────────────────────────────────────────────────────────────────────────

# ─────────────────────────────────────────────────────────────────────────────
# 5. _generate_briefings — propiedad best-effort (no toca BD real)
# ─────────────────────────────────────────────────────────────────────────────

def test_generate_briefings_is_best_effort():
    """Si build_briefing_from_headlines lanza para todos los (ticker,locale),
    _generate_briefings captura los errores, NO propaga, y devuelve (0, 3)."""
    from unittest.mock import MagicMock, patch
    import data_pipeline.flows.daily_pipeline as pipeline_mod

    mock_log = MagicMock()
    mock_engine = MagicMock()

    with (
        patch.object(pipeline_mod, "create_engine", return_value=mock_engine),
        patch.object(pipeline_mod, "fetch_news_for_briefing", return_value=(["h1", "h2"], 0.2)),
        patch.object(pipeline_mod, "build_briefing_from_headlines",
                     side_effect=RuntimeError("Groq is down")),
        patch.object(pipeline_mod, "write_briefing_cache"),
    ):
        generated, skipped = pipeline_mod._generate_briefings(
            db_url="postgresql:///dummy",
            tickers=["SPY"],
            today_iso="2026-06-25",
            log=mock_log,
        )

    assert generated == 0
    assert skipped == 3  # es + en + gl, todos saltados
    assert mock_log.warning.call_count == 3
    mock_engine.dispose.assert_called_once()


@pytest.mark.slow
def test_write_briefing_cache_do_nothing(briefing_db):
    """Segunda escritura con misma clave (date,ticker,locale) no sobrescribe."""
    from sqlalchemy import create_engine

    engine = create_engine(briefing_db, pool_pre_ping=True)
    try:
        first = BriefingResult(
            content="Primera versión del briefing.",
            sentiment_summary="positive",
            highlights=["H1", "H2"],
            generated_at="2026-06-25T10:00:00+00:00",
        )
        write_briefing_cache(engine, "2026-06-25", "SPY", "es", first)

        second = BriefingResult(
            content="Contenido completamente distinto.",
            sentiment_summary="negative",
            highlights=["X1"],
            generated_at="2026-06-25T11:00:00+00:00",
        )
        write_briefing_cache(engine, "2026-06-25", "SPY", "es", second)

        cached = read_cached_briefing(engine, "2026-06-25", "SPY", "es")
    finally:
        engine.dispose()

    assert cached is not None
    assert cached.content == "Primera versión del briefing.", (
        "DO NOTHING debe preservar la primera inserción"
    )
    assert cached.sentiment_summary == "positive"
    assert cached.highlights == ["H1", "H2"]
