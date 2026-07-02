"""
Tests para data_pipeline/tasks/finnhub_news.py

Cobertura:
  1. test_finnhub_endpoint_url_construction        — parámetros correctos a la API
  2. test_finnhub_sentiment_uses_lm_scorer         — score LM positivo en titular positivo
  3. test_finnhub_handles_empty_response           — lista vacía → DataFrame vacío
  4. test_finnhub_handles_rate_limit_429           — HTTP 429 → vacío + WARNING
  5. test_finnhub_handles_api_limit_message        — dict con "API limit reached" → vacío
  6. test_relevance_score_heuristic                — SPY en related → 1.0; ausente → 0.8
  7. test_published_at_timezone_correct            — Unix timestamp → UTC TIMESTAMPTZ
  8. test_fetch_finnhub_news_returns_correct_shape — DataFrame con columnas y index correctos
"""

from datetime import date, datetime, timedelta
from unittest.mock import MagicMock, patch
from zoneinfo import ZoneInfo

import pandas as pd
import pytest

from data_pipeline.tasks.finnhub_news import (
    _fetch_finnhub_range,
    _lm_sentiment_score,
    _parse_finnhub_articles,
    _relevance_score,
    fetch_finnhub_news,
)


# =============================================================================
# Fixtures
# =============================================================================

def _finnhub_article(
    headline: str = "Strong impressive growth in tech sector",
    url: str = "https://example.com/article/1",
    related: str = "SPY,AAPL",
    ts: int = 1716127200,  # 2024-05-19 UTC
) -> dict:
    return {
        "category": "company news",
        "datetime": ts,
        "headline": headline,
        "id":       12345,
        "image":    "",
        "related":  related,
        "source":   "Reuters",
        "summary":  "Summary text.",
        "url":      url,
    }


# =============================================================================
# Test 1 — URL y parámetros de la llamada
# =============================================================================

pytestmark = pytest.mark.slow

def test_finnhub_endpoint_url_construction():
    """Los parámetros enviados a /company-news son los esperados."""
    with patch("data_pipeline.tasks.finnhub_news.requests.get") as mock_get:
        mock_resp = MagicMock()
        mock_resp.status_code = 200
        mock_resp.json.return_value = []
        mock_resp.raise_for_status.return_value = None
        mock_get.return_value = mock_resp

        _fetch_finnhub_range(
            symbol="SPY",
            from_date=date(2024, 1, 1),
            to_date=date(2024, 1, 7),
            api_key="testkey",
        )

    mock_get.assert_called_once()
    _, kwargs = mock_get.call_args
    params = kwargs.get("params", {})

    assert params["symbol"] == "SPY"
    assert params["from"] == "2024-01-01"
    assert params["to"] == "2024-01-07"
    assert params["token"] == "testkey"
    assert "https://finnhub.io" in mock_get.call_args[0][0]


# =============================================================================
# Test 2 — Scorer LM
# =============================================================================

def test_finnhub_sentiment_uses_lm_scorer():
    """Un titular con términos positivos del léxico LM produce score > 0."""
    # "strong", "impressive", "growth" son palabras positivas del léxico LM
    score = _lm_sentiment_score("strong impressive growth outstanding")
    assert score > 0, f"Score esperado > 0, obtenido: {score}"

    # Titular negativo
    score_neg = _lm_sentiment_score("loss failure bankruptcy default")
    assert score_neg < 0, f"Score esperado < 0, obtenido: {score_neg}"

    # Ninguna palabra financiera → near zero
    score_neutral = _lm_sentiment_score("the quick brown fox jumps")
    assert abs(score_neutral) < 0.1, f"Score esperado ~0, obtenido: {score_neutral}"


# =============================================================================
# Test 3 — Respuesta vacía
# =============================================================================

def test_finnhub_handles_empty_response():
    """feed=[] no rompe el pipeline, retorna DataFrame vacío con columnas correctas."""
    with patch("data_pipeline.tasks.finnhub_news.requests.get") as mock_get, \
         patch("data_pipeline.tasks.finnhub_news.get_secret", return_value="key"):
        mock_resp = MagicMock()
        mock_resp.status_code = 200
        mock_resp.json.return_value = []
        mock_resp.raise_for_status.return_value = None
        mock_get.return_value = mock_resp

        result = fetch_finnhub_news.__wrapped__(
            market_ticker="SPY",
            last_date=date.today() - timedelta(days=2),
            db_url=None,
            max_requests=1,
        )

    assert isinstance(result, pd.DataFrame)
    assert result.empty


# =============================================================================
# Test 4 — Rate limit HTTP 429
# =============================================================================

def test_finnhub_handles_rate_limit_429(caplog):
    """HTTP 429 se logea como WARNING y devuelve None (no propaga excepción)."""
    import logging

    with patch("data_pipeline.tasks.finnhub_news.requests.get") as mock_get:
        mock_resp = MagicMock()
        mock_resp.status_code = 429
        mock_get.return_value = mock_resp

        with caplog.at_level(logging.WARNING, logger="data_pipeline.tasks.finnhub_news"):
            result = _fetch_finnhub_range("SPY", date(2024, 1, 1), date(2024, 1, 7), "key")

    assert result is None
    assert any("rate limit" in r.message.lower() or "429" in r.message for r in caplog.records)


# =============================================================================
# Test 5 — Mensaje de API limit en respuesta JSON
# =============================================================================

def test_finnhub_handles_api_limit_message(caplog):
    """Respuesta dict con 'API limit reached' devuelve None + WARNING."""
    import logging

    with patch("data_pipeline.tasks.finnhub_news.requests.get") as mock_get:
        mock_resp = MagicMock()
        mock_resp.status_code = 200
        mock_resp.json.return_value = {"error": "API limit reached"}
        mock_resp.raise_for_status.return_value = None
        mock_get.return_value = mock_resp

        with caplog.at_level(logging.WARNING, logger="data_pipeline.tasks.finnhub_news"):
            result = _fetch_finnhub_range("SPY", date(2024, 1, 1), date(2024, 1, 7), "key")

    assert result is None
    assert any("limit" in r.message.lower() for r in caplog.records)


# =============================================================================
# Test 6 — Heurística de relevance_score
# =============================================================================

def test_relevance_score_heuristic():
    """SPY en related → 1.0; ausente pero ticker solicitado → 0.8."""
    art_with_spy = _finnhub_article(related="SPY,AAPL")
    assert _relevance_score(art_with_spy, "SPY") == 1.0

    art_without_spy = _finnhub_article(related="AAPL,MSFT")
    assert _relevance_score(art_without_spy, "SPY") == 0.8

    art_empty_related = _finnhub_article(related="")
    assert _relevance_score(art_empty_related, "SPY") == 0.8


# =============================================================================
# Test 7 — Timezone UTC correcto
# =============================================================================

def test_published_at_timezone_correct():
    """Unix timestamp se convierte a datetime UTC (TIMESTAMPTZ compatible)."""
    ts_unix = 1716127200  # 2024-05-19 14:00:00 UTC
    articles = [_finnhub_article(ts=ts_unix)]

    records = _parse_finnhub_articles(articles, "SPY")
    assert len(records) == 1

    pub = records[0]["published_at"]
    assert pub.tzinfo is not None, "published_at debe tener tzinfo"
    # Verificar que es UTC
    utc_zone = ZoneInfo("UTC")
    pub_utc = pub.astimezone(utc_zone)
    assert pub_utc.year == 2024
    assert pub_utc.month == 5
    assert pub_utc.day == 19


# =============================================================================
# Test 8 — Shape del DataFrame devuelto
# =============================================================================

def test_fetch_finnhub_news_returns_correct_shape():
    """fetch_finnhub_news devuelve DataFrame con las columnas y el índice correctos."""
    fake_articles = [
        _finnhub_article(
            headline="strong growth",
            url="https://ex.com/a1",
            ts=1716127200,  # 2024-05-19
        ),
        _finnhub_article(
            headline="loss failure",
            url="https://ex.com/a2",
            ts=1716213600,  # 2024-05-20
        ),
    ]

    with patch("data_pipeline.tasks.finnhub_news.requests.get") as mock_get, \
         patch("data_pipeline.tasks.finnhub_news.get_secret", return_value="key"):
        mock_resp = MagicMock()
        mock_resp.status_code = 200
        mock_resp.json.return_value = fake_articles
        mock_resp.raise_for_status.return_value = None
        mock_get.return_value = mock_resp

        result = fetch_finnhub_news.__wrapped__(
            market_ticker="SPY",
            last_date=date(2024, 5, 17),
            db_url=None,
            max_requests=1,
        )

    assert isinstance(result, pd.DataFrame)
    assert not result.empty
    assert "news_sentiment_score" in result.columns
    assert "news_article_count" in result.columns
    assert result.index.name == "date"
    assert isinstance(result.index, pd.DatetimeIndex)
    # article_count debe ser entero positivo
    assert (result["news_article_count"] > 0).all()


# =============================================================================
# Tests Prompt C — DT-SENT-08: fix de next_trading_day en fetch_finnhub_news
# =============================================================================

def test_finnhub_friday_news_goes_to_monday():
    """DT-SENT-08: noticia Finnhub publicada el viernes debe ir al lunes siguiente.

    El bug original usaba + pd.Timedelta(days=1) (día calendario), lo que
    mapeaba viernes → sábado. El fix usa next_trading_day() para que
    viernes → lunes y las noticias no se pierdan.

    Viernes 2024-01-12 → lunes 2024-01-15.
    Unix timestamp 2024-01-12 12:00 UTC = 1705060800
    """
    friday_ts = 1705060800  # 2024-01-12 12:00 UTC

    fake_articles = [
        _finnhub_article(
            headline="strong market growth",
            url="https://example.com/friday-article",
            ts=friday_ts,
        ),
    ]

    with patch("data_pipeline.tasks.finnhub_news.requests.get") as mock_get, \
         patch("data_pipeline.tasks.finnhub_news.get_secret", return_value="key"):
        mock_resp = MagicMock()
        mock_resp.status_code = 200
        mock_resp.json.return_value = fake_articles
        mock_resp.raise_for_status.return_value = None
        mock_get.return_value = mock_resp

        result = fetch_finnhub_news.__wrapped__(
            market_ticker="SPY",
            last_date=date(2024, 1, 10),
            db_url=None,
            max_requests=1,
        )

    assert isinstance(result, pd.DataFrame)
    assert not result.empty, "El resultado no debe estar vacío para noticias del viernes"

    # La noticia del viernes 2024-01-12 debe aparecer el lunes 2024-01-15
    monday   = pd.Timestamp("2024-01-15")
    saturday = pd.Timestamp("2024-01-13")

    assert monday in result.index, (
        f"La noticia del viernes 2024-01-12 debe estar en {monday} (lunes). "
        f"Índice actual: {list(result.index)}"
    )
    assert saturday not in result.index, (
        f"El sábado 2024-01-13 no debe tener datos. "
        f"Índice actual: {list(result.index)}"
    )
