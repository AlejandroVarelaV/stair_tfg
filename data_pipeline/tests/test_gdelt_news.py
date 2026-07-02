"""
Tests para data_pipeline/tasks/gdelt_news.py

Todos los tests usan mocks de BigQuery — ninguno realiza llamadas reales
(consumirían cuota y romperían en CI sin credenciales).

Cobertura:
  1.  test_normalize_gdelt_tone              — normalización avgTone [-15,+15] → [-1,+1]
  2.  test_extract_title_from_extras_present — PAGE_TITLE encontrado en Extras
  3.  test_extract_title_from_extras_missing — Extras sin PAGE_TITLE → None
  4.  test_extract_title_from_extras_none    — Extras=None → None
  5.  test_relevance_score_economic_theme    — tema económico +0.5
  6.  test_relevance_score_sp500_org         — mención S&P 500 +0.3
  7.  test_relevance_score_top_tier_source   — fuente top-tier +0.2
  8.  test_relevance_score_full_match        — combinación clipeada a 1.0
  9.  test_cost_guard_raises_on_excess       — dry-run supera threshold → excepción
  10. test_fetch_gdelt_news_mocked_bq        — mock completo del cliente BQ
  11. test_gdelt_uses_partition_filter       — query SQL contiene _PARTITIONTIME
"""

from __future__ import annotations

from datetime import date, datetime, timezone
from typing import Any
from unittest.mock import MagicMock, patch

import pandas as pd
import pytest

from data_pipeline.tasks.gdelt_news import (
    GdeltCostExceededError,
    _GKG_QUERY,
    _DEFAULT_FINANCIAL_SOURCES,
    extract_title_from_extras,
    fetch_gdelt_news,
    normalize_gdelt_tone,
    _relevance_score_gdelt,
    estimate_query_cost,
)


# =============================================================================
# 1. normalize_gdelt_tone
# =============================================================================

pytestmark = pytest.mark.slow

class TestNormalizeGdeltTone:
    def test_positive_clip(self):
        assert normalize_gdelt_tone(15.0) == pytest.approx(1.0)

    def test_negative_clip(self):
        assert normalize_gdelt_tone(-15.0) == pytest.approx(-1.0)

    def test_zero(self):
        assert normalize_gdelt_tone(0.0) == pytest.approx(0.0)

    def test_moderate_negative(self):
        assert normalize_gdelt_tone(-5.0) == pytest.approx(-0.5)

    def test_moderate_positive(self):
        assert normalize_gdelt_tone(3.0) == pytest.approx(0.3)

    def test_extreme_positive_clips_to_1(self):
        assert normalize_gdelt_tone(50.0) == pytest.approx(1.0)

    def test_extreme_negative_clips_to_minus1(self):
        assert normalize_gdelt_tone(-50.0) == pytest.approx(-1.0)


# =============================================================================
# 2–4. extract_title_from_extras
# =============================================================================

class TestExtractTitleFromExtras:
    def test_present(self):
        extras = "<PAGE_TITLE>Stocks rise on Fed signal</PAGE_TITLE>"
        assert extract_title_from_extras(extras) == "Stocks rise on Fed signal"

    def test_present_with_whitespace(self):
        extras = "<PAGE_TITLE>  S&P 500 hits record  </PAGE_TITLE>"
        assert extract_title_from_extras(extras) == "S&P 500 hits record"

    def test_present_multiline(self):
        extras = "<PAGE_TITLE>Markets\nrally after\nFed statement</PAGE_TITLE>"
        result = extract_title_from_extras(extras)
        assert result is not None
        assert "Markets" in result

    def test_missing_tag(self):
        extras = "<OTHER_TAG>some content</OTHER_TAG>"
        assert extract_title_from_extras(extras) is None

    def test_none_input(self):
        assert extract_title_from_extras(None) is None

    def test_empty_string(self):
        assert extract_title_from_extras("") is None

    def test_truncates_at_500(self):
        long_title = "A" * 600
        extras = f"<PAGE_TITLE>{long_title}</PAGE_TITLE>"
        result = extract_title_from_extras(extras)
        assert result is not None
        assert len(result) == 500

    def test_empty_tag_returns_none(self):
        extras = "<PAGE_TITLE>   </PAGE_TITLE>"
        assert extract_title_from_extras(extras) is None


# =============================================================================
# 5–8. _relevance_score_gdelt
# =============================================================================

class TestRelevanceScoreGdelt:
    def test_economic_theme_gives_half_point(self):
        score = _relevance_score_gdelt(
            themes="ECON_STOCKMARKET;OTHER",
            orgs="",
            source_publisher="example.com",
        )
        assert score == pytest.approx(0.5)

    def test_bus_stock_market_theme(self):
        score = _relevance_score_gdelt(
            themes="BUS_STOCK_MARKET",
            orgs="",
            source_publisher="example.com",
        )
        assert score == pytest.approx(0.5)

    def test_sp500_org_adds_point3(self):
        score = _relevance_score_gdelt(
            themes="",
            orgs="S&P 500 index climbs",
            source_publisher="example.com",
        )
        assert score == pytest.approx(0.3)

    def test_top_tier_source_adds_point2(self):
        score = _relevance_score_gdelt(
            themes="",
            orgs="",
            source_publisher="reuters.com",
        )
        assert score == pytest.approx(0.2)

    def test_bloomberg_is_top_tier(self):
        score = _relevance_score_gdelt(
            themes="",
            orgs="",
            source_publisher="bloomberg.com",
        )
        assert score == pytest.approx(0.2)

    def test_full_match_clips_to_1(self):
        # theme(+0.5) + org(+0.3) + top_tier(+0.2) = 1.0, clipeado a 1.0
        score = _relevance_score_gdelt(
            themes="ECON_STOCKMARKET",
            orgs="S&P 500",
            source_publisher="reuters.com",
        )
        assert score == pytest.approx(1.0)

    def test_all_empty_is_zero(self):
        score = _relevance_score_gdelt(
            themes="",
            orgs="",
            source_publisher="unknown.com",
        )
        assert score == pytest.approx(0.0)

    def test_none_inputs_handled(self):
        score = _relevance_score_gdelt(None, None, None)
        assert score == pytest.approx(0.0)


# =============================================================================
# 9. test_cost_guard_raises_on_excess
# =============================================================================

def test_cost_guard_raises_on_excess():
    """Si estimate_query_cost reporta bytes > max_bytes_billed → GdeltCostExceededError."""
    mock_job = MagicMock()
    mock_job.total_bytes_processed = 100_000_000_000  # 100 GB

    mock_client = MagicMock()
    mock_client.query.return_value = mock_job

    with patch("data_pipeline.tasks.gdelt_news._get_bq_client", return_value=mock_client):
        with pytest.raises(GdeltCostExceededError, match="superando el umbral"):
            # .__wrapped__ llama la función sin el envoltorio Prefect (igual que otros
            # tests de este proyecto: ver test_finnhub_news.py)
            fetch_gdelt_news.__wrapped__(
                start_date=date(2023, 1, 1),
                end_date=date(2023, 2, 1),
                max_bytes_billed=1_000_000_000,  # 1 GB — muy por debajo del estimado
            )


# =============================================================================
# 10. test_fetch_gdelt_news_mocked_bq
# =============================================================================

def _make_fake_bq_df() -> pd.DataFrame:
    """DataFrame fake con el schema que devuelve BigQuery."""
    return pd.DataFrame({
        "published_at":    [
            pd.Timestamp("2024-01-15 10:00:00", tz="UTC"),
            pd.Timestamp("2024-01-15 14:00:00", tz="UTC"),
            pd.Timestamp("2024-01-16 09:00:00", tz="UTC"),
        ],
        "url": [
            "https://reuters.com/article/1",
            "https://bloomberg.com/article/2",
            "https://wsj.com/article/3",
        ],
        "source_publisher": ["reuters.com", "bloomberg.com", "wsj.com"],
        "themes":    ["ECON_STOCKMARKET", "BUS_STOCK_MARKET", "ECON_STOCKMARKET"],
        "avg_tone":  [2.5, -1.0, 3.0],
        "word_count": [500.0, 300.0, 700.0],
        "orgs":      ["S&P 500", "", "Standard & Poor"],
        "Extras":    [
            "<PAGE_TITLE>Stocks rally</PAGE_TITLE>",
            None,
            "<PAGE_TITLE>Markets surge</PAGE_TITLE>",
        ],
    })


def test_fetch_gdelt_news_mocked_bq():
    """Mock completo del cliente BQ: verifica shape y valores del agregado diario."""
    fake_df = _make_fake_bq_df()

    mock_job_dryrun = MagicMock()
    mock_job_dryrun.total_bytes_processed = 500_000_000  # 0.5 GB — bajo el umbral

    mock_job_real = MagicMock()
    mock_job_real.to_dataframe.return_value = fake_df

    mock_client = MagicMock()

    def query_side_effect(sql, job_config=None):
        if job_config and getattr(job_config, "dry_run", False):
            return mock_job_dryrun
        return mock_job_real

    mock_client.query.side_effect = query_side_effect

    with patch("data_pipeline.tasks.gdelt_news._get_bq_client", return_value=mock_client):
        result = fetch_gdelt_news.__wrapped__(
            market_ticker="SPY",
            start_date=date(2024, 1, 15),
            end_date=date(2024, 1, 17),
            db_url=None,  # No persiste en BD en este test
            max_bytes_billed=50_000_000_000,
        )

    # El resultado debe tener 2 días distintos (15-ene y 16-ene → T+1: 16 y 17)
    assert isinstance(result, pd.DataFrame)
    assert len(result) == 2
    assert "news_sentiment_score" in result.columns
    assert "news_article_count" in result.columns

    # El primer día (16-ene en T+1) tiene 2 artículos del 15-ene
    assert result["news_article_count"].sum() == 3

    # Scores deben estar en [-1, +1]
    assert result["news_sentiment_score"].between(-1.0, 1.0).all()


def test_fetch_gdelt_news_empty_result():
    """Si BigQuery devuelve DataFrame vacío, la función devuelve DataFrame vacío."""
    mock_job_dryrun = MagicMock()
    mock_job_dryrun.total_bytes_processed = 100_000_000  # 100 MB

    mock_job_real = MagicMock()
    mock_job_real.to_dataframe.return_value = pd.DataFrame()

    mock_client = MagicMock()

    def query_side_effect(sql, job_config=None):
        if job_config and getattr(job_config, "dry_run", False):
            return mock_job_dryrun
        return mock_job_real

    mock_client.query.side_effect = query_side_effect

    with patch("data_pipeline.tasks.gdelt_news._get_bq_client", return_value=mock_client):
        result = fetch_gdelt_news.__wrapped__(
            start_date=date(2024, 1, 15),
            end_date=date(2024, 1, 16),
        )

    assert isinstance(result, pd.DataFrame)
    assert result.empty


# =============================================================================
# 11. test_gdelt_uses_partition_filter
# =============================================================================

def test_gdelt_uses_partition_filter():
    """Verificación estática: la query SQL contiene _PARTITIONTIME.

    Sin este filtro, BigQuery escanea el dataset completo (~6 TB),
    quemando el free tier mensual. Esta prueba previene regresiones
    accidentales que eliminen el partition filter.
    """
    assert "_PARTITIONTIME" in _GKG_QUERY, (
        "CRÍTICO: La query GKG no contiene filtro _PARTITIONTIME. "
        "Sin este filtro BigQuery escanea ~6 TB. Añadir: "
        "WHERE _PARTITIONTIME >= TIMESTAMP(@start_date) "
        "AND _PARTITIONTIME < TIMESTAMP(@end_date)"
    )


def test_gdelt_query_uses_both_partition_bounds():
    """Verifica que la query usa ambos límites del rango de partición (>= y <)."""
    assert "_PARTITIONTIME >=" in _GKG_QUERY
    assert "_PARTITIONTIME <" in _GKG_QUERY


def test_gdelt_query_uses_parameters_not_literals():
    """Verifica que la query usa parámetros (@) en lugar de literales concatenados."""
    assert "@start_date" in _GKG_QUERY
    assert "@end_date" in _GKG_QUERY
    assert "@financial_sources" in _GKG_QUERY


# =============================================================================
# 12. Regresión PIT-02: artículos de viernes/finde → lunes, no sábado/domingo
# =============================================================================

def _make_weekend_bq_df() -> pd.DataFrame:
    """Artículos publicados en viernes y sábado — deben ir al lunes siguiente."""
    return pd.DataFrame({
        "published_at": [
            pd.Timestamp("2024-01-05 20:00:00", tz="UTC"),  # viernes
            pd.Timestamp("2024-01-06 10:00:00", tz="UTC"),  # sábado
            pd.Timestamp("2024-01-07 15:00:00", tz="UTC"),  # domingo
            pd.Timestamp("2024-01-08 09:00:00", tz="UTC"),  # lunes
        ],
        "url": [
            "https://reuters.com/a/1",
            "https://reuters.com/a/2",
            "https://reuters.com/a/3",
            "https://reuters.com/a/4",
        ],
        "source_publisher": ["reuters.com"] * 4,
        "themes":    ["ECON_STOCKMARKET"] * 4,
        "avg_tone":  [1.0, 2.0, -1.0, 0.5],
        "word_count": [300.0, 400.0, 200.0, 500.0],
        "orgs":      ["S&P 500"] * 4,
        "Extras":    [None] * 4,
    })


def test_gdelt_weekend_articles_go_to_monday():
    """Regresión PIT-02: artículos de vie/sáb/dom se atribuyen al lunes, no al sáb/dom/lun.

    Con el bug anterior (+1 calendario), los artículos del viernes iban al sábado
    (que no existe en market_features) y se perdían. Con next_trading_day van al lunes.
    """
    fake_df = _make_weekend_bq_df()

    mock_job_dryrun = MagicMock()
    mock_job_dryrun.total_bytes_processed = 100_000_000

    mock_job_real = MagicMock()
    mock_job_real.to_dataframe.return_value = fake_df

    mock_client = MagicMock()

    def query_side_effect(sql, job_config=None):
        if job_config and getattr(job_config, "dry_run", False):
            return mock_job_dryrun
        return mock_job_real

    mock_client.query.side_effect = query_side_effect

    with patch("data_pipeline.tasks.gdelt_news._get_bq_client", return_value=mock_client):
        result = fetch_gdelt_news.__wrapped__(
            market_ticker="SPY",
            start_date=date(2024, 1, 5),
            end_date=date(2024, 1, 9),
            db_url=None,
            max_bytes_billed=50_000_000_000,
        )

    assert isinstance(result, pd.DataFrame)
    assert not result.empty

    market_dates = result.index.tolist()
    market_date_strs = [str(d.date()) for d in market_dates]

    # Viernes(5), sábado(6), domingo(7) → todos al lunes 8-ene
    # Lunes(8) → martes 9-ene
    assert "2024-01-08" in market_date_strs, (
        f"Artículos de vie/sáb/dom deben atribuirse al lunes 2024-01-08. "
        f"market_dates={market_date_strs}"
    )
    # Ningún sábado ni domingo debe aparecer como market_date
    weekday_nums = [pd.Timestamp(d).weekday() for d in market_dates]
    assert all(w < 5 for w in weekday_nums), (
        f"market_date no debe ser sábado ni domingo. "
        f"weekdays={weekday_nums}, dates={market_date_strs}"
    )
    # El lunes 8-ene debe agregar los 3 artículos del fin de semana (vie+sáb+dom)
    monday = pd.Timestamp("2024-01-08")
    assert monday in result.index, f"Lunes 2024-01-08 no en índice: {result.index.tolist()}"
    assert result.loc[monday, "news_article_count"] == 3, (
        f"Lunes debe tener 3 artículos (vie+sáb+dom), "
        f"tiene {result.loc[monday, 'news_article_count']}"
    )
