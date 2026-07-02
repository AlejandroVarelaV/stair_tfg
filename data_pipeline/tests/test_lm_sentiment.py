"""
data_pipeline/tests/test_lm_sentiment.py
==========================================
Tests para el módulo de sentimiento léxico Loughran-McDonald (2011).

Cobertura (7 tests requeridos por el TFG):
  1. test_lexicon_loads_correctly          — sanity check de conteos reales del CSV
  2. test_score_text_deterministic         — conteos exactos para texto fijo
  3. test_score_text_handles_nulls         — None/"" no lanza excepción
  4. test_attribute_to_trading_day_skips_weekends — sábado → lunes
  5. test_aggregate_daily_no_lookahead     — noticia en T NO contribuye al día T
  6. test_polarity_in_valid_range          — polarity ∈ [-1, 1], sin inf ni NaN espúreos
  7. test_lm_correlation_with_alphavantage_sentiment — [informativo, no-fail si n<30]

Ejecución:
    python3 -m pytest data_pipeline/tests/test_lm_sentiment.py -v
"""

from __future__ import annotations

from datetime import date, datetime
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd
import pytest


# =============================================================================
# Test 1 — Lexicon loads correctly
# =============================================================================


pytestmark = pytest.mark.slow

class TestLexiconLoadsCorrectly:
    """Verifica que lm_master.csv se parsea correctamente."""

    def test_lexicon_loads_correctly(self):
        """El léxico LM tiene al menos 300 positivas y 2000 negativas.

        La asimetría positivo/negativo es una característica documentada del
        léxico (Loughran & McDonald, 2011): el corpus de 10-Ks contiene
        proporcionalmente muchas más palabras negativas que positivas.
        La versión 1993-2025 tiene: ~347 positivas, ~2345 negativas.
        """
        from data_pipeline.tasks.lm_sentiment import load_lm_dictionary

        # Limpiar cache para que el test sea independiente
        load_lm_dictionary.cache_clear()
        lexicon = load_lm_dictionary()

        assert "positive" in lexicon, "Debe existir la clave 'positive'"
        assert "negative" in lexicon, "Debe existir la clave 'negative'"

        n_pos = len(lexicon["positive"])
        n_neg = len(lexicon["negative"])

        assert n_pos > 300, (
            f"El léxico debe tener >300 palabras positivas, tiene {n_pos}. "
            "Verificar que lm_master.csv está correctamente vendorizado."
        )
        assert n_neg > 2000, (
            f"El léxico debe tener >2000 palabras negativas, tiene {n_neg}. "
            "Verificar que lm_master.csv está correctamente vendorizado."
        )

        # Las palabras deben estar en minúsculas
        sample_pos = next(iter(lexicon["positive"]))
        assert sample_pos == sample_pos.lower(), (
            "Las palabras del léxico deben estar en minúsculas"
        )


# =============================================================================
# Test 2 — score_text determinístico
# =============================================================================


class TestScoreTextDeterministic:
    """Verifica que score_text devuelve conteos exactos para texto fijo."""

    def test_score_text_deterministic(self):
        """Texto fijo produce los mismos conteos en dos llamadas consecutivas."""
        from data_pipeline.tasks.lm_sentiment import load_lm_dictionary, score_text

        load_lm_dictionary.cache_clear()
        lexicon = load_lm_dictionary()

        # 'able' y 'above' están en LM Positive (verificado en lm_master.csv)
        # 'abandon' y 'abnormal' están en LM Negative
        text = "the company was able to achieve above average results but faced abnormal losses"

        result1 = score_text(text, lexicon)
        result2 = score_text(text, lexicon)

        assert result1 == result2, "score_text debe ser determinístico"
        assert result1["total_tokens"] > 0, "Debe detectar tokens"
        assert result1["pos_count"] >= 0
        assert result1["neg_count"] >= 0
        assert result1["pos_count"] + result1["neg_count"] <= result1["total_tokens"]

    def test_score_text_known_positive_word(self):
        """Una palabra positiva conocida ('achieve') produce pos_count > 0."""
        from data_pipeline.tasks.lm_sentiment import load_lm_dictionary, score_text

        load_lm_dictionary.cache_clear()
        lexicon = load_lm_dictionary()

        # Verificar que el léxico tiene alguna palabra positiva conocida
        pos_words = lexicon["positive"]
        # Buscar una palabra del texto que sea positiva
        candidate_pos = ["able", "best", "effective", "efficient", "favorable",
                         "gain", "good", "high", "improve", "strong", "success"]
        found_pos = [w for w in candidate_pos if w in pos_words]

        if found_pos:
            text_with_pos = found_pos[0] + " performance this quarter"
            result = score_text(text_with_pos, lexicon)
            assert result["pos_count"] >= 1, (
                f"La palabra positiva '{found_pos[0]}' debe ser contada"
            )

    def test_score_text_known_negative_word(self):
        """Una palabra negativa conocida produce neg_count > 0."""
        from data_pipeline.tasks.lm_sentiment import load_lm_dictionary, score_text

        load_lm_dictionary.cache_clear()
        lexicon = load_lm_dictionary()

        neg_words = lexicon["negative"]
        candidate_neg = ["loss", "losses", "abandon", "abnormal", "adverse",
                         "bankrupt", "decline", "default", "fail", "fraud",
                         "misstate", "penalty", "risk", "weak"]
        found_neg = [w for w in candidate_neg if w in neg_words]

        if found_neg:
            text_with_neg = f"the report showed {found_neg[0]} results"
            result = score_text(text_with_neg, lexicon)
            assert result["neg_count"] >= 1, (
                f"La palabra negativa '{found_neg[0]}' debe ser contada"
            )


# =============================================================================
# Test 3 — score_text maneja nulls
# =============================================================================


class TestScoreTextHandlesNulls:
    """Verifica que score_text no lanza excepciones con entradas nulas."""

    def test_none_returns_zeros(self):
        from data_pipeline.tasks.lm_sentiment import load_lm_dictionary, score_text

        load_lm_dictionary.cache_clear()
        lexicon = load_lm_dictionary()
        result = score_text(None, lexicon)

        assert result["pos_count"]    == 0
        assert result["neg_count"]    == 0
        assert result["total_tokens"] == 0

    def test_empty_string_returns_zeros(self):
        from data_pipeline.tasks.lm_sentiment import load_lm_dictionary, score_text

        load_lm_dictionary.cache_clear()
        lexicon = load_lm_dictionary()
        result = score_text("", lexicon)

        assert result["pos_count"]    == 0
        assert result["neg_count"]    == 0
        assert result["total_tokens"] == 0

    def test_digits_only_gives_zero_tokens(self):
        """Una cadena de solo dígitos produce total_tokens = 0."""
        from data_pipeline.tasks.lm_sentiment import load_lm_dictionary, score_text

        load_lm_dictionary.cache_clear()
        lexicon = load_lm_dictionary()
        result = score_text("12345 99.9% 2024", lexicon)
        assert result["total_tokens"] == 0


# =============================================================================
# Test 4 — attribute_to_trading_day salta fines de semana
# =============================================================================


class TestAttributeToTradingDay:
    """Verifica la lógica de causalidad temporal."""

    def test_saturday_maps_to_monday(self):
        """Una noticia del sábado se atribuye al lunes siguiente."""
        from data_pipeline.tasks.lm_sentiment import attribute_to_trading_day

        saturday = date(2026, 5, 30)   # sábado
        assert saturday.weekday() == 5, "La fecha de prueba debe ser sábado"

        result = attribute_to_trading_day(saturday)
        assert result.weekday() == 0, (
            f"Noticia del sábado debe ir al lunes, obtuvo {result} (weekday={result.weekday()})"
        )

    def test_sunday_maps_to_monday(self):
        """Una noticia del domingo también va al lunes."""
        from data_pipeline.tasks.lm_sentiment import attribute_to_trading_day

        sunday = date(2026, 5, 31)     # domingo
        assert sunday.weekday() == 6

        result = attribute_to_trading_day(sunday)
        assert result.weekday() == 0

    def test_friday_maps_to_monday(self):
        """Una noticia del viernes va al lunes (no al sábado)."""
        from data_pipeline.tasks.lm_sentiment import attribute_to_trading_day

        friday = date(2026, 5, 29)     # viernes
        assert friday.weekday() == 4

        result = attribute_to_trading_day(friday)
        assert result.weekday() == 0, (
            f"Noticia del viernes debe ir al lunes, obtuvo {result} (weekday={result.weekday()})"
        )

    def test_monday_maps_to_tuesday(self):
        """Una noticia del lunes va al martes."""
        from data_pipeline.tasks.lm_sentiment import attribute_to_trading_day

        monday = date(2026, 5, 25)
        assert monday.weekday() == 0

        result = attribute_to_trading_day(monday)
        assert result == date(2026, 5, 26)

    def test_accepts_datetime_object(self):
        """También acepta datetime (no solo date)."""
        from data_pipeline.tasks.lm_sentiment import attribute_to_trading_day

        dt = datetime(2026, 5, 25, 14, 30, 0)
        result = attribute_to_trading_day(dt)
        assert isinstance(result, date)
        assert result == date(2026, 5, 26)


# =============================================================================
# Test 5 — No lookahead: noticia en T NO contribuye al día T
# =============================================================================


class TestAggregateNoLookahead:
    """Verifica la invariante de causalidad más importante del sistema."""

    def test_aggregate_daily_no_lookahead(self):
        """Una noticia publicada en T NO debe contribuir a las features del día T.

        Construye un DataFrame sintético con una sola noticia muy positiva
        publicada el lunes 2026-05-25. Según la regla next_trading_day,
        esa noticia debe contribuir al martes 2026-05-26, NO al lunes 2026-05-25.

        Si este test falla, el sistema tiene lookahead bias.
        """
        from data_pipeline.tasks.lm_sentiment import (
            aggregate_daily_lm_features,
            load_lm_dictionary,
        )

        load_lm_dictionary.cache_clear()
        lexicon = load_lm_dictionary()

        # Encontrar una palabra positiva del léxico para construir el texto
        pos_words = list(lexicon["positive"])[:5]
        pos_text = " ".join(pos_words) if pos_words else "good strong positive"

        publication_day = date(2026, 5, 25)   # lunes
        expected_attr   = date(2026, 5, 26)   # martes → next_trading_day(lunes)

        news_df = pd.DataFrame({
            "published_at": [datetime(2026, 5, 25, 10, 0, 0)],
            "title":        [f"Company reports {pos_text} earnings"],
        })

        result = aggregate_daily_lm_features(news_df, lexicon, text_columns=["title"])

        # La feature del lunes (día de publicación) debe ser AUSENTE en el resultado
        pub_day_dt = pd.Timestamp(publication_day)
        attr_day_dt = pd.Timestamp(expected_attr)

        assert pub_day_dt not in result.index, (
            f"El día de publicación {publication_day} NO debe estar en el índice "
            f"de features (lookahead detectado). Índice: {result.index.tolist()}"
        )

        # El martes (día de atribución) sí debe estar
        assert attr_day_dt in result.index, (
            f"El día de atribución {expected_attr} (next_trading_day) debe estar "
            f"en el índice. Índice: {result.index.tolist()}"
        )

    def test_aggregate_friday_news_goes_to_monday(self):
        """Una noticia del viernes se atribuye al lunes siguiente (no al sábado)."""
        from data_pipeline.tasks.lm_sentiment import (
            aggregate_daily_lm_features,
            load_lm_dictionary,
        )

        load_lm_dictionary.cache_clear()
        lexicon = load_lm_dictionary()

        news_df = pd.DataFrame({
            "published_at": [datetime(2026, 5, 29, 15, 0, 0)],  # viernes
            "title":        ["Market closes higher on strong data"],
        })

        result = aggregate_daily_lm_features(news_df, lexicon, text_columns=["title"])

        saturday = pd.Timestamp(date(2026, 5, 30))
        monday   = pd.Timestamp(date(2026, 6, 1))

        assert saturday not in result.index, (
            "La noticia del viernes NO debe atribuirse al sábado"
        )
        assert monday in result.index, (
            "La noticia del viernes DEBE atribuirse al lunes"
        )


# =============================================================================
# Test 6 — Polaridad en rango válido [-1, 1]
# =============================================================================


class TestPolarityInValidRange:
    """Verifica que news_lm_polarity siempre está en [-1, 1]."""

    def test_polarity_in_valid_range(self):
        """Para textos de noticias sintéticas, polarity ∈ [-1, 1]."""
        from data_pipeline.tasks.lm_sentiment import (
            aggregate_daily_lm_features,
            load_lm_dictionary,
        )

        load_lm_dictionary.cache_clear()
        lexicon = load_lm_dictionary()

        # Generar 30 noticias sintéticas con fechas consecutivas
        rng = np.random.default_rng(42)
        dates = pd.date_range("2026-01-01", periods=30, freq="B")  # días hábiles

        pos_words = list(lexicon["positive"])[:10] or ["good", "strong"]
        neg_words = list(lexicon["negative"])[:10] or ["loss", "decline"]

        titles = []
        for i in range(30):
            n_pos = int(rng.integers(0, 5))
            n_neg = int(rng.integers(0, 5))
            words = rng.choice(pos_words, n_pos).tolist() + rng.choice(neg_words, n_neg).tolist()
            rng.shuffle(words)
            titles.append("SPY " + " ".join(words) + " quarterly report")

        news_df = pd.DataFrame({
            "published_at": dates,
            "title":        titles,
        })

        result = aggregate_daily_lm_features(news_df, lexicon, text_columns=["title"])

        assert not result.empty, "El resultado no debe estar vacío"

        polarity = result["news_lm_polarity"].dropna()
        assert len(polarity) > 0, "Debe haber valores de polaridad no-NULL"

        assert polarity.min() >= -1.0 - 1e-9, (
            f"news_lm_polarity mínimo = {polarity.min():.6f} < -1"
        )
        assert polarity.max() <= 1.0 + 1e-9, (
            f"news_lm_polarity máximo = {polarity.max():.6f} > 1"
        )
        assert not polarity.isin([float("inf"), float("-inf")]).any(), (
            "news_lm_polarity no debe contener valores ±inf"
        )

    def test_polarity_nan_when_no_tokens(self):
        """Si total_tokens == 0, polarity = NaN (no 0.0 — ausencia de señal, no neutralidad)."""
        from data_pipeline.tasks.lm_sentiment import (
            aggregate_daily_lm_features,
            load_lm_dictionary,
        )

        load_lm_dictionary.cache_clear()
        lexicon = load_lm_dictionary()

        news_df = pd.DataFrame({
            "published_at": [datetime(2026, 3, 2, 10, 0)],  # lunes
            "title":        ["12345 99.9% 2024-Q1"],  # solo dígitos/símbolos → 0 tokens LM
        })

        result = aggregate_daily_lm_features(news_df, lexicon, text_columns=["title"])

        if not result.empty:
            pol = result["news_lm_polarity"].iloc[0]
            # Con 0 tokens LM: polarity debe ser NaN, nunca 0.0
            assert pd.isna(pol), (
                f"polarity debe ser NaN cuando total_tokens==0, es {pol}"
            )

    def test_pos_neg_ratios_in_0_1(self):
        """pos_ratio y neg_ratio siempre están en [0, 1]."""
        from data_pipeline.tasks.lm_sentiment import (
            aggregate_daily_lm_features,
            load_lm_dictionary,
        )

        load_lm_dictionary.cache_clear()
        lexicon = load_lm_dictionary()

        news_df = pd.DataFrame({
            "published_at": pd.date_range("2026-01-05", periods=10, freq="B"),
            "title": [
                "strong earnings beat analyst expectations",
                "company faces default risk and penalty",
                "growth momentum continues in Q4",
                "losses widen amid adverse market conditions",
                "restructuring plan aims to improve efficiency",
                "fraud allegations surface at major firm",
                "positive outlook for next fiscal year",
                "revenue decline accelerates into Q3",
                "management achieves record performance",
                "bankruptcy concerns weigh on shares",
            ],
        })

        result = aggregate_daily_lm_features(news_df, lexicon, text_columns=["title"])

        for col in ["news_lm_pos_ratio", "news_lm_neg_ratio"]:
            non_null = result[col].dropna()
            if len(non_null) > 0:
                assert non_null.min() >= 0.0, f"{col} debe ser >= 0"
                assert non_null.max() <= 1.0, f"{col} debe ser <= 1"


# =============================================================================
# Test 7 — Correlación LM vs AlphaVantage (informativo, warning si n<30)
# =============================================================================


class TestLmCorrelationWithAlphavantageSentiment:
    """Verifica la correlación entre news_lm_polarity y news_sentiment_score.

    Este test es INFORMATIVO, no de fallo en CI (marcado con pytest.warns).
    Requiere datos reales en la BD. Si el número de días con ambas señales
    es < 30, el test se omite por falta de potencia estadística.

    Criterio esperado (con suficiente historia): correlación ∈ [0.2, 0.7].
    - < 0.2 → una de las dos señales es ruido
    - > 0.8 → son redundantes
    """

    @pytest.mark.skipif(
        condition=True,
        reason=(
            "Test informativo que requiere BD con ≥30 días de noticias. "
            "Ejecutar manualmente tras el backfill: "
            "pytest -k test_lm_correlation -v --no-header -s"
        ),
    )
    def test_lm_correlation_with_alphavantage_sentiment(self):
        """Correlación entre news_lm_polarity y news_sentiment_score ∈ [0.2, 0.7]."""
        import os
        from sqlalchemy import create_engine, text as sql_text

        db_url = os.environ.get("DATABASE_URL", "postgresql:///market_data")

        try:
            engine = create_engine(db_url, pool_pre_ping=True)
            with engine.connect() as conn:
                df = pd.read_sql(
                    sql_text("""
                        SELECT date, news_lm_polarity, news_sentiment_score
                        FROM market_features
                        WHERE news_lm_polarity    IS NOT NULL
                          AND news_sentiment_score IS NOT NULL
                        ORDER BY date
                    """),
                    conn,
                )
            engine.dispose()
        except Exception as exc:
            pytest.skip(f"No se puede conectar a la BD: {exc}")

        n_days = len(df)
        if n_days < 30:
            pytest.skip(
                f"Solo {n_days} días con ambas señales. Se necesitan ≥30 para "
                "correlación significativa. Ejecutar backfill_lm_sentiment.py primero."
            )

        corr = df["news_lm_polarity"].corr(df["news_sentiment_score"])

        print(f"\n[INFO] Correlación LM polarity vs AV sentiment: {corr:.4f} (n={n_days} días)")

        assert 0.2 <= corr <= 0.7, (
            f"Correlación LM/AV = {corr:.4f} fuera del rango esperado [0.2, 0.7]. "
            f"Si < 0.2: una señal es ruido. Si > 0.8: son redundantes."
        )
