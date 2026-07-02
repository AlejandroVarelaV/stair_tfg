"""
Tests para merge_news_sources (data_pipeline/tasks/sentiment.py)

Cobertura:
  1. test_merge_sources_weighted_average      — fórmula weighted mean correcta (2 fuentes)
  2. test_merge_sources_av_empty              — solo Finnhub → devuelve Finnhub
  3. test_merge_sources_fh_empty              — solo AV → devuelve AV
  4. test_merge_sources_both_empty            — ambos vacíos → DataFrame vacío
  5. test_merge_sources_outer_join            — días de solo una fuente se conservan
  6. test_merge_three_sources_weighted_average — weighted mean correcto con 3 fuentes
  7. test_merge_gdelt_none_keeps_existing_behavior — gdelt=None produce output idéntico a 2 fuentes
"""

import pandas as pd
import pytest

from data_pipeline.tasks.sentiment import merge_news_sources


def _make_df(data: dict) -> pd.DataFrame:
    """Crea un DataFrame de sentimiento con DatetimeIndex name='date'."""
    df = pd.DataFrame(data)
    df.index = pd.DatetimeIndex(df.index)
    df.index.name = "date"
    return df


# =============================================================================
# Test 1 — Weighted average correcta
# =============================================================================

pytestmark = pytest.mark.slow

def test_merge_sources_weighted_average():
    """
    AV:  score=0.5,  article_count=10
    FH:  score=-0.3, article_count=30
    Esperado: (0.5*10 + -0.3*30) / 40 = (5 - 9) / 40 = -4/40 = -0.1
    """
    date_idx = pd.DatetimeIndex(["2024-01-15"])

    av_df = _make_df({
        "news_sentiment_score": [0.5],
        "news_article_count":   [10],
    })
    av_df.index = date_idx

    fh_df = _make_df({
        "news_sentiment_score": [-0.3],
        "news_article_count":   [30],
    })
    fh_df.index = date_idx

    result = merge_news_sources(av_df, fh_df)

    assert len(result) == 1
    assert result.loc[date_idx[0], "news_article_count"] == 40
    merged_score = result.loc[date_idx[0], "news_sentiment_score"]
    assert abs(merged_score - (-0.1)) < 1e-9, (
        f"Weighted mean esperado -0.1, obtenido {merged_score}"
    )


# =============================================================================
# Test 2 — AV vacío
# =============================================================================

def test_merge_sources_av_empty():
    """Si AV está vacío, el resultado es el DataFrame de Finnhub sin cambios."""
    fh_df = _make_df({
        "news_sentiment_score": [0.2, -0.1],
        "news_article_count":   [5, 8],
    })
    fh_df.index = pd.DatetimeIndex(["2024-01-15", "2024-01-16"])

    result = merge_news_sources(pd.DataFrame(), fh_df)

    assert len(result) == 2
    pd.testing.assert_series_equal(
        result["news_sentiment_score"],
        fh_df["news_sentiment_score"],
    )


# =============================================================================
# Test 3 — Finnhub vacío
# =============================================================================

def test_merge_sources_fh_empty():
    """Si Finnhub está vacío, el resultado es el DataFrame de AV sin cambios."""
    av_df = _make_df({
        "news_sentiment_score": [0.3],
        "news_article_count":   [12],
    })
    av_df.index = pd.DatetimeIndex(["2024-01-15"])

    result = merge_news_sources(av_df, pd.DataFrame())

    assert len(result) == 1
    assert result.loc[pd.Timestamp("2024-01-15"), "news_sentiment_score"] == pytest.approx(0.3)


# =============================================================================
# Test 4 — Ambos vacíos
# =============================================================================

def test_merge_sources_both_empty():
    """Ambos vacíos → DataFrame vacío con las columnas correctas."""
    result = merge_news_sources(pd.DataFrame(), pd.DataFrame())

    assert isinstance(result, pd.DataFrame)
    assert result.empty
    assert "news_sentiment_score" in result.columns
    assert "news_article_count" in result.columns


# =============================================================================
# Test 5 — Outer join preserva días de solo una fuente
# =============================================================================

def test_merge_sources_outer_join():
    """Días donde solo una fuente tiene datos se preservan en el resultado."""
    # AV solo tiene el día 15; Finnhub solo tiene el día 16
    av_df = _make_df({
        "news_sentiment_score": [0.4],
        "news_article_count":   [5],
    })
    av_df.index = pd.DatetimeIndex(["2024-01-15"])

    fh_df = _make_df({
        "news_sentiment_score": [-0.2],
        "news_article_count":   [7],
    })
    fh_df.index = pd.DatetimeIndex(["2024-01-16"])

    result = merge_news_sources(av_df, fh_df)

    assert len(result) == 2, "Outer join debe preservar 2 días distintos"
    assert pd.Timestamp("2024-01-15") in result.index
    assert pd.Timestamp("2024-01-16") in result.index
    # El día 15 solo tiene datos de AV → count = 5
    assert result.loc[pd.Timestamp("2024-01-15"), "news_article_count"] == 5
    # El día 16 solo tiene datos de Finnhub → count = 7
    assert result.loc[pd.Timestamp("2024-01-16"), "news_article_count"] == 7


# =============================================================================
# Test 6 — Tres fuentes: weighted average correcto
# =============================================================================

def test_merge_three_sources_weighted_average():
    """
    AV:    score=0.5,  article_count=10
    FH:    score=-0.3, article_count=30
    GDELT: score=0.1,  article_count=100

    Total artículos: 140
    Weighted mean: (0.5*10 + -0.3*30 + 0.1*100) / 140
                 = (5 - 9 + 10) / 140
                 = 6 / 140
                 ≈ 0.042857...
    """
    date_idx = pd.DatetimeIndex(["2024-01-15"])

    av_df = _make_df({"news_sentiment_score": [0.5],  "news_article_count": [10]})
    av_df.index = date_idx

    fh_df = _make_df({"news_sentiment_score": [-0.3], "news_article_count": [30]})
    fh_df.index = date_idx

    gdelt_df = _make_df({"news_sentiment_score": [0.1], "news_article_count": [100]})
    gdelt_df.index = date_idx

    result = merge_news_sources(av_df, fh_df, gdelt_df)

    assert len(result) == 1
    assert result.loc[date_idx[0], "news_article_count"] == 140

    expected_score = (0.5 * 10 + (-0.3) * 30 + 0.1 * 100) / 140
    actual_score = result.loc[date_idx[0], "news_sentiment_score"]
    assert abs(actual_score - expected_score) < 1e-9, (
        f"Weighted mean esperado {expected_score:.6f}, obtenido {actual_score:.6f}"
    )


# =============================================================================
# Test 7 — gdelt=None mantiene el comportamiento existente de 2 fuentes
# =============================================================================

def test_merge_gdelt_none_keeps_existing_behavior():
    """Pasar gdelt=None produce output idéntico al de la firma de dos fuentes."""
    date_idx = pd.DatetimeIndex(["2024-01-15"])

    av_df = _make_df({"news_sentiment_score": [0.5], "news_article_count": [10]})
    av_df.index = date_idx

    fh_df = _make_df({"news_sentiment_score": [-0.3], "news_article_count": [30]})
    fh_df.index = date_idx

    result_two   = merge_news_sources(av_df, fh_df)
    result_three = merge_news_sources(av_df, fh_df, None)

    pd.testing.assert_frame_equal(result_two, result_three)


def test_merge_gdelt_empty_df_same_as_none():
    """Pasar gdelt=pd.DataFrame() produce el mismo output que gdelt=None."""
    date_idx = pd.DatetimeIndex(["2024-01-15"])

    av_df = _make_df({"news_sentiment_score": [0.4], "news_article_count": [8]})
    av_df.index = date_idx

    fh_df = _make_df({"news_sentiment_score": [0.2], "news_article_count": [12]})
    fh_df.index = date_idx

    result_none  = merge_news_sources(av_df, fh_df, None)
    result_empty = merge_news_sources(av_df, fh_df, pd.DataFrame())

    pd.testing.assert_frame_equal(result_none, result_empty)
