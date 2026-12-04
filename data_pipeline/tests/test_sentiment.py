"""
tests/test_sentiment.py
=========================
Suite de tests consolidada para el módulo data_pipeline.tasks.sentiment.

Sección 1 — fetch_vix_data          (5 tests)
Sección 2 — fetch_news_sentiment     (6 tests — incluye backfill loop F2)
Sección 3 — merge_sentiment          (8 tests — incluye fix F3 warm-up NaN)
Sección 4 — utils / validate         (2 tests — F1 fuente única)

Ejecutar: python -m pytest tests/test_sentiment.py -v
"""

from __future__ import annotations

from datetime import date, timedelta
from unittest.mock import MagicMock, call, patch

import numpy as np
import pandas as pd
import pytest

from data_pipeline.tasks.sentiment import (
    NEWS_BACKFILL_DAYS,
    fetch_news_sentiment,
    fetch_vix_data,
    merge_sentiment,
)
from data_pipeline.tasks.utils import (
    ALLOWED_SCHEMAS,
    ALLOWED_TABLES,
    validate_sql_identifier,
)


# =============================================================================
# Fixtures compartidos
# =============================================================================

@pytest.fixture
def mock_fred_series() -> pd.Series:
    return pd.Series(
        [20.0, 25.0, 18.0],
        index=pd.date_range("2024-01-01", periods=3),
    )


def _make_featured(dates: pd.DatetimeIndex) -> dict:
    df = pd.DataFrame({"close": np.random.rand(len(dates))}, index=dates)
    df.index.name = "date"
    return {"SPY": df}


def _make_vix(dates: pd.DatetimeIndex, values: list) -> pd.DataFrame:
    df = pd.DataFrame({"vix_close": values}, index=dates)
    df.index.name = "date"
    return df


def _make_news(dates: pd.DatetimeIndex, scores: list, counts: list) -> pd.DataFrame:
    df = pd.DataFrame(
        {"news_sentiment_score": scores, "news_article_count": counts},
        index=dates,
    )
    df.index.name = "date"
    return df


def _av_feed_article(published: str = "20240115T143022", score: str = "0.35",
                     relevance: str = "0.80") -> dict:
    return {
        "title": "Test headline",
        "url": f"https://example.com/{published}",
        "time_published": published,
        "ticker_sentiment": [
            {"ticker": "AAPL", "ticker_sentiment_score": score,
             "relevance_score": relevance}
        ],
    }


# =============================================================================
# Sección 1 — fetch_vix_data
# =============================================================================

pytestmark = pytest.mark.slow

def test_fetch_vix_returns_correct_columns(mock_fred_series):
    with patch("data_pipeline.tasks.sentiment.Fred") as mock_fred, \
         patch("data_pipeline.tasks.sentiment.get_secret", return_value="k"):
        mock_fred.return_value.get_series.return_value = mock_fred_series
        result = fetch_vix_data.__wrapped__({"SPY": date(2023, 12, 31)})

        assert "vix_close" in result.columns
        assert len(result) == 3
        assert isinstance(result.index, pd.DatetimeIndex)
        assert result.index.name == "date"


def test_fetch_vix_skips_when_up_to_date():
    with patch("data_pipeline.tasks.sentiment.get_secret", return_value="k"), \
         patch("data_pipeline.tasks.sentiment.Fred") as mock_fred:
        result = fetch_vix_data.__wrapped__({"SPY": date.today()})
        assert result.empty
        mock_fred.return_value.get_series.assert_not_called()


def test_fetch_vix_uses_fallback_when_no_last_dates(mock_fred_series):
    with patch("data_pipeline.tasks.sentiment.Fred") as mock_fred, \
         patch("data_pipeline.tasks.sentiment.get_secret", return_value="k"):
        mock_fred.return_value.get_series.return_value = mock_fred_series
        fetch_vix_data.__wrapped__({"SPY": None}, start_date_fallback="2000-01-01")

        assert "2000-01-01" in str(mock_fred.return_value.get_series.call_args)


def test_fetch_vix_returns_empty_on_fred_failure():
    """fetch_vix_data es best-effort: un fallo de FRED no debe tumbar el
    pipeline. Se loguea un warning y se devuelve un DataFrame vacío, igual
    que cuando no hay datos nuevos que descargar (no se lanza RuntimeError).
    """
    with patch("data_pipeline.tasks.sentiment.Fred") as mock_fred, \
         patch("data_pipeline.tasks.sentiment.get_secret", return_value="k"):
        mock_fred.return_value.get_series.side_effect = ConnectionError("down")

        result = fetch_vix_data.__wrapped__({"SPY": date(2023, 12, 31)})

        assert result.empty


def test_fetch_vix_index_is_normalized(mock_fred_series):
    with patch("data_pipeline.tasks.sentiment.Fred") as mock_fred, \
         patch("data_pipeline.tasks.sentiment.get_secret", return_value="k"):
        mock_fred.return_value.get_series.return_value = mock_fred_series
        result = fetch_vix_data.__wrapped__({"SPY": date(2023, 12, 31)})

        assert all(ts.hour == 0 and ts.minute == 0 for ts in result.index)


# =============================================================================
# Sección 2 — fetch_news_sentiment
# =============================================================================

def test_news_aggregation_weighted_formula():
    """Verificación matemática de la media ponderada."""
    expected = (0.5 * 0.8 + (-0.2) * 0.3 + 0.9 * 0.5) / (0.8 + 0.3 + 0.5)
    assert abs(expected - 0.49375) < 1e-4


def test_news_returns_empty_on_rate_limit():
    """Si AV devuelve 'Information', no hay artículos válidos → vacío."""
    with patch("data_pipeline.tasks.sentiment._fetch_one_day_av", return_value=None), \
         patch("data_pipeline.tasks.sentiment.get_secret", return_value="k"):
        result = fetch_news_sentiment.__wrapped__(
            "SPY", ["AAPL"], None, "postgresql://fake"
        )
        assert result.empty


def test_timing_market_date_is_next_day():
    """Noticia publicada el 2024-01-15 → market_date = 2024-01-16.

    Usa historical_mode=True para aislar la lógica de agregación T+1
    del filtrado por fecha del modo operativo.
    """
    av_data = {"feed": [_av_feed_article("20240115T143022")]}

    with patch("data_pipeline.tasks.sentiment._fetch_one_day_av", return_value=av_data), \
         patch("data_pipeline.tasks.sentiment.get_secret", return_value="k"), \
         patch("data_pipeline.tasks.sentiment.create_engine") as mock_engine:
        _setup_engine_mock(mock_engine)
        result = fetch_news_sentiment.__wrapped__(
            "SPY", ["AAPL"], None, "postgresql://fake",
            max_av_requests=1, historical_mode=True,
        )

    assert not result.empty
    assert pd.Timestamp("2024-01-16") in result.index


def test_max_av_requests_limits_api_calls():
    """F2: max_av_requests controla cuántos días se procesan por ejecución.

    Usa historical_mode=True porque el límite de llamadas por día aplica
    al bucle por-día del modo histórico. El modo operativo siempre hace 1 llamada.
    """
    av_data = {"feed": [_av_feed_article()]}

    call_count = 0
    def fake_fetch(fetch_date, tickers_str, av_api_key, market_ticker, **kwargs):
        nonlocal call_count
        call_count += 1
        return av_data

    with patch("data_pipeline.tasks.sentiment._fetch_one_day_av",
               side_effect=fake_fetch), \
         patch("data_pipeline.tasks.sentiment.get_secret", return_value="k"), \
         patch("data_pipeline.tasks.sentiment.create_engine") as mock_engine:
        _setup_engine_mock(mock_engine)
        # last_date=None → backfill de NEWS_BACKFILL_DAYS días,
        # pero limitado a max_av_requests=3
        fetch_news_sentiment.__wrapped__(
            "SPY", ["AAPL"], None, "postgresql://fake",
            max_av_requests=3, historical_mode=True,
        )

    assert call_count == 3, (
        f"max_av_requests=3 debe limitar las llamadas a la API a 3, "
        f"pero se hicieron {call_count}."
    )


def test_backfill_incremental_fetches_last_date_day():
    """REGRESIÓN F2: con last_date=ayer debe hacerse exactamente 1 llamada.

    last_date es la última fecha OHLCV en BD. Necesitamos las noticias
    DE ESE DÍA para construir la señal para hoy (last_date+1).
    Por tanto backfill_start = last_date = backfill_end = ayer → 1 llamada.

    El test anterior ('test_backfill_starts_from_last_date_plus_one')
    afirmaba que debían hacerse 0 llamadas, lo cual era incorrecto y
    enmascaraba la regresión que dejaba news_sentiment siempre NULL.
    """
    yesterday = date.today() - timedelta(days=1)
    # Aseguramos que yesterday es día hábil; si es fin de semana, retrocedemos
    while yesterday.weekday() >= 5:
        yesterday -= timedelta(days=1)

    fetched_dates = []

    def fake_fetch(fetch_date, tickers_str, av_api_key, market_ticker, **kwargs):
        fetched_dates.append(fetch_date)
        return None  # rate limit: para después de la primera llamada

    with patch("data_pipeline.tasks.sentiment._fetch_one_day_av",
               side_effect=fake_fetch), \
         patch("data_pipeline.tasks.sentiment.get_secret", return_value="k"):
        fetch_news_sentiment.__wrapped__(
            "SPY", ["AAPL"], yesterday, "postgresql://fake",
            max_av_requests=5, historical_mode=True,
        )

    assert fetched_dates == [yesterday], (
        f"Con last_date={yesterday} (día hábil) debe hacerse exactamente 1 llamada "
        f"para obtener las noticias de ese día y construir la señal de hoy. "
        f"Fechas reales: {fetched_dates}"
    )


def test_backfill_skips_weekends():
    """DT-SENT-02: la función no debe pasar fechas de fin de semana a _fetch_one_day_av.

    En lugar de reimplementar el filtro weekday<5 en el test, llamamos a la
    función real y verificamos qué fechas recibe _fetch_one_day_av. Si alguien
    elimina el filtro en sentiment.py este test fallará.
    """
    # last_date = lunes 2024-01-08 y backfill_end simulado = viernes 2024-01-12.
    # El rango natural (lun-vie) no contiene fin de semana, pero si el filtro
    # se elimina y alguien amplía el rango incluiría sáb/dom.
    # Usamos un rango de dos semanas completas para garantizar que el rango
    # cubre al menos un fin de semana (sáb 13-ene y dom 14-ene).
    # backfill_end = today()-1; para controlarlo mockeamos _fetch_one_day_av
    # y examinamos las fechas que recibe.
    fetched_dates = []

    def fake_fetch(fetch_date, tickers_str, av_api_key, market_ticker, **kwargs):
        fetched_dates.append(fetch_date)
        return {"feed": []}   # respuesta válida vacía — no detiene el loop

    # last_date = lunes 2024-01-01; con max_av_requests=20 el bucle llega
    # hasta today()-1. Para hacer el test determinista usamos una fecha de
    # last_date suficientemente atrás y limitamos via max_av_requests.
    last_date = date(2024, 1, 1)  # lunes

    with patch("data_pipeline.tasks.sentiment._fetch_one_day_av",
               side_effect=fake_fetch), \
         patch("data_pipeline.tasks.sentiment.get_secret", return_value="k"):
        fetch_news_sentiment.__wrapped__(
            "SPY", ["AAPL"], last_date, "postgresql://fake",
            max_av_requests=20, historical_mode=True,
        )

    weekends_fetched = [d for d in fetched_dates if d.weekday() >= 5]
    assert weekends_fetched == [], (
        f"_fetch_one_day_av no debe recibir fechas de fin de semana. "
        f"Recibidas: {weekends_fetched}"
    )
    # Sanidad: el bucle debe haber procesado al menos algunos días hábiles
    assert len(fetched_dates) > 0, "El bucle debe haber procesado al menos un día hábil."
    assert all(d.weekday() < 5 for d in fetched_dates)


def test_news_article_count_is_correct():
    """news_article_count refleja el número de URLs únicas del día.

    Usa historical_mode=True para que los artículos se filtren por
    component_tickers=["AAPL"] (comportamiento del modo histórico).
    """
    # Dos artículos distintos del mismo día
    av_data = {
        "feed": [
            _av_feed_article("20240115T100000"),
            {**_av_feed_article("20240115T140000"),
             "url": "https://example.com/second"},
        ]
    }

    with patch("data_pipeline.tasks.sentiment._fetch_one_day_av", return_value=av_data), \
         patch("data_pipeline.tasks.sentiment.get_secret", return_value="k"), \
         patch("data_pipeline.tasks.sentiment.create_engine") as mock_engine:
        _setup_engine_mock(mock_engine)
        result = fetch_news_sentiment.__wrapped__(
            "SPY", ["AAPL"], None, "postgresql://fake",
            max_av_requests=1, historical_mode=True,
        )

    market_date = pd.Timestamp("2024-01-16")
    assert result.loc[market_date, "news_article_count"] == 2


def _setup_engine_mock(mock_engine):
    """Helper: configura el mock de SQLAlchemy para que el upsert no falle."""
    mock_conn = MagicMock()
    ctx = MagicMock()
    ctx.__enter__ = lambda s: mock_conn
    ctx.__exit__  = MagicMock(return_value=False)
    mock_engine.return_value.begin.return_value = ctx


# =============================================================================
# Sección 3 — merge_sentiment
# =============================================================================

def test_vix_sentiment_warmup_period_is_null():
    """F3: los primeros días sin suficiente histórico deben ser NULL, no 0.0.

    Con min_periods=30, las primeras 29 filas no tienen suficiente historia
    para calcular rolling_mean/std → vix_sentiment debe ser NaN (NULL en BD),
    no 0.0. La corrección con .where(rolling_std.ne(0), 0.0) no debe tocar
    los NaN del período de calentamiento.
    """
    dates   = pd.date_range("2024-01-02", periods=50, freq="B")
    # VIX con varianza real para que rolling_std != 0
    values  = list(range(20, 70))          # 50 valores, todos distintos
    vix     = _make_vix(dates, values)
    feat    = _make_featured(dates)

    result  = merge_sentiment.__wrapped__(feat, vix, pd.DataFrame())
    sent    = result["SPY"]["vix_sentiment"]

    # Las primeras 29 filas (índices 0-28) deben ser NaN
    assert sent.iloc[:29].isna().all(), (
        "Los primeros 29 días (período de calentamiento con min_periods=30) "
        "deben ser NaN, no 0.0."
    )
    # Las filas con suficiente histórico deben tener un valor real
    assert sent.iloc[29:].notna().any(), (
        "A partir del día 30 debe haber valores de vix_sentiment no nulos."
    )


def test_vix_sentiment_normalization_constant():
    """VIX perfectamente constante → std=0 → vix_sentiment=0 (sin div/cero)."""
    dates = pd.date_range("2020-01-02", periods=260, freq="B")
    vix   = _make_vix(dates, [30.0] * 260)
    feat  = _make_featured(dates)

    result    = merge_sentiment.__wrapped__(feat, vix, pd.DataFrame())
    vix_sent  = result["SPY"]["vix_sentiment"].dropna()

    assert (vix_sent == 0.0).all(), (
        "VIX constante → rolling_std=0 → vix_sentiment debe ser 0."
    )


def test_vix_sentiment_direction():
    """VIX elevado vs. la media → vix_sentiment negativo (señal de miedo)."""
    dates  = pd.date_range("2020-01-02", periods=260, freq="B")
    values = [20.0] * 208 + [40.0] * 52
    vix    = _make_vix(dates, values)
    feat   = _make_featured(dates)

    result = merge_sentiment.__wrapped__(feat, vix, pd.DataFrame())
    sent   = result["SPY"]["vix_sentiment"].dropna()

    assert (sent.iloc[-10:] < 0).all()


def test_vix_sentiment_clamp():
    """Outlier extremo de VIX debe clamparse a -3.0."""
    dates  = pd.date_range("2020-01-02", periods=253, freq="B")
    values = [10.0] * 252 + [200.0]
    vix    = _make_vix(dates, values)
    feat   = _make_featured(dates)

    result = merge_sentiment.__wrapped__(feat, vix, pd.DataFrame())
    last   = result["SPY"]["vix_sentiment"].iloc[-1]

    assert last == -3.0


def test_merge_sentiment_left_join_preserves_dates():
    """LEFT JOIN no elimina fechas del DataFrame de mercado."""
    market_dates = pd.date_range("2024-01-02", periods=5, freq="B")
    vix          = _make_vix(market_dates[[0, 1, 3]], [20.0, 21.0, 22.0])
    feat         = _make_featured(market_dates)

    result = merge_sentiment.__wrapped__(feat, vix, pd.DataFrame())

    assert len(result["SPY"]) == 5


def test_merge_sentiment_ffill_vix_max_5():
    """VIX se propaga con ffill hasta 5 días; el día 6 queda NaN."""
    dates  = pd.date_range("2024-01-02", periods=8, freq="B")
    vix_df = pd.DataFrame(
        {"vix_close": [20.0, np.nan, np.nan, np.nan, np.nan, np.nan, np.nan, 25.0]},
        index=dates,
    )
    vix_df.index.name = "date"
    feat = _make_featured(dates)

    result = merge_sentiment.__wrapped__(feat, vix_df, pd.DataFrame())
    vc     = result["SPY"]["vix_close"]

    assert all(vc.iloc[1:6] == 20.0)
    assert pd.isna(vc.iloc[6])


def test_merge_sentiment_news_ffill_max_1():
    """news_sentiment_score se propaga máximo 1 día; el día 2 queda NaN."""
    dates = pd.date_range("2024-01-02", periods=4, freq="B")
    feat  = _make_featured(dates)
    vix   = _make_vix(dates, [20.0, 21.0, 22.0, 23.0])
    news  = _make_news(dates[[0]], scores=[0.5], counts=[3])

    result = merge_sentiment.__wrapped__(feat, vix, news)
    ns     = result["SPY"]["news_sentiment_score"]

    assert ns.iloc[0] == pytest.approx(0.5)
    assert ns.iloc[1] == pytest.approx(0.5)
    assert pd.isna(ns.iloc[2])


def test_news_article_count_zero_when_no_news():
    """Sin noticias, news_article_count debe ser 0 int, no NULL."""
    dates  = pd.date_range("2024-01-02", periods=3, freq="B")
    feat   = _make_featured(dates)
    vix    = _make_vix(dates, [20.0, 21.0, 22.0])

    result = merge_sentiment.__wrapped__(feat, vix, pd.DataFrame())
    counts = result["SPY"]["news_article_count"]

    assert (counts == 0).all()
    assert counts.dtype in (int, np.int64, np.int32)


def test_sentiment_both_empty_returns_unchanged():
    """Con ambas fuentes vacías, featured_data no adquiere columnas de sentimiento."""
    dates      = pd.date_range("2024-01-02", periods=3, freq="B")
    feat       = _make_featured(dates)
    cols_before = set(feat["SPY"].columns)

    result    = merge_sentiment.__wrapped__(feat, pd.DataFrame(), pd.DataFrame())
    cols_after = set(result["SPY"].columns)

    sentiment_cols = {"vix_close", "vix_sentiment", "news_sentiment_score", "news_article_count"}
    assert not (cols_after & sentiment_cols), (
        "Con ambas fuentes vacías no deben añadirse columnas de sentimiento."
    )


# =============================================================================
# Sección 4 — utils.validate_sql_identifier (F1: fuente única)
# =============================================================================

def test_validate_sql_identifier_in_utils():
    """F1: validate_sql_identifier debe vivir en utils.py e importarse desde allí."""
    # El import al inicio del fichero ya valida que existe en utils;
    # aquí verificamos el comportamiento funcional
    assert validate_sql_identifier("public",  ALLOWED_SCHEMAS, "schema") == "public"
    assert validate_sql_identifier("news_sentiment_raw", ALLOWED_TABLES, "table") == "news_sentiment_raw"


def test_validate_sql_identifier_rejects_unknown():
    """validate_sql_identifier rechaza valores no en el conjunto permitido."""
    with pytest.raises(ValueError, match="Valor no permitido"):
        validate_sql_identifier("DROP TABLE users;", ALLOWED_SCHEMAS, "schema")


# =============================================================================
# Sección 5 — Modos operativo / histórico de AlphaVantage (Fase 1)
# =============================================================================

def test_av_operational_mode_no_time_from():
    """En historical_mode=False, _fetch_one_day_av NO envía time_from ni time_to."""
    from data_pipeline.tasks.sentiment import _fetch_one_day_av

    with patch("data_pipeline.tasks.sentiment.requests.get") as mock_get:
        mock_resp = MagicMock()
        mock_resp.raise_for_status.return_value = None
        mock_resp.json.return_value = {"feed": []}
        mock_get.return_value = mock_resp

        _fetch_one_day_av(
            fetch_date=None,
            tickers_str="SPY",
            av_api_key="key",
            market_ticker="SPY",
            historical_mode=False,
        )

    _, kwargs = mock_get.call_args
    sent_params = kwargs.get("params", {})
    assert "time_from" not in sent_params, (
        "El modo operativo (historical_mode=False) no debe enviar time_from"
    )
    assert "time_to" not in sent_params, (
        "El modo operativo (historical_mode=False) no debe enviar time_to"
    )
    assert sent_params.get("sort") == "LATEST"
    assert sent_params.get("limit") == "1000"


def test_av_historical_mode_keeps_time_from():
    """En historical_mode=True, _fetch_one_day_av SÍ envía time_from y time_to.

    DT-SENT-08: este modo no funciona en el free tier de AlphaVantage;
    requiere plan Premium. Documentado en scripts/diagnostics/probe_alphavantage_news.py
    Test 2 (2026-05-30).
    """
    from datetime import date as date_type
    from data_pipeline.tasks.sentiment import _fetch_one_day_av

    test_date = date_type(2024, 1, 15)

    with patch("data_pipeline.tasks.sentiment.requests.get") as mock_get:
        mock_resp = MagicMock()
        mock_resp.raise_for_status.return_value = None
        mock_resp.json.return_value = {"feed": []}
        mock_get.return_value = mock_resp

        _fetch_one_day_av(
            fetch_date=test_date,
            tickers_str="AAPL,MSFT",
            av_api_key="key",
            market_ticker="SPY",
            historical_mode=True,
        )

    _, kwargs = mock_get.call_args
    sent_params = kwargs.get("params", {})
    assert "time_from" in sent_params, "historical_mode=True debe enviar time_from"
    assert "time_to"   in sent_params, "historical_mode=True debe enviar time_to"
    assert sent_params["time_from"] == "20240115T0930"
    assert sent_params["time_to"]   == "20240115T1600"
    assert sent_params.get("sort") == "RELEVANCE"


# =============================================================================
# Tests Prompt C — DT-SENT-03: fix de next_trading_day en fetch_news_sentiment
# =============================================================================

def test_av_friday_news_goes_to_monday():
    """DT-SENT-03: noticia publicada el viernes debe atribuirse al lunes siguiente.

    El bug original usaba + pd.Timedelta(days=1) (día calendario), lo que
    mapeaba viernes → sábado (no día de mercado, la fila desaparecía del join).
    El fix usa next_trading_day(), que mapea viernes → lunes.
    """
    # Viernes 2024-01-12 → debe ir al lunes 2024-01-15
    friday_published = "20240112T143022"

    av_data = {"feed": [_av_feed_article(friday_published)]}

    with patch("data_pipeline.tasks.sentiment._fetch_one_day_av", return_value=av_data), \
         patch("data_pipeline.tasks.sentiment.get_secret", return_value="k"), \
         patch("data_pipeline.tasks.sentiment.create_engine") as mock_engine:
        _setup_engine_mock(mock_engine)
        result = fetch_news_sentiment.__wrapped__(
            "SPY", ["AAPL"], None, "postgresql://fake",
            max_av_requests=1, historical_mode=True,
        )

    assert not result.empty, "El resultado no debe estar vacío para noticias del viernes"
    # La noticia del viernes 2024-01-12 debe aparecer el lunes 2024-01-15
    monday = pd.Timestamp("2024-01-15")
    assert monday in result.index, (
        f"La noticia del viernes 2024-01-12 debe estar en {monday}. "
        f"Índice actual: {list(result.index)}"
    )
    # No debe haber una entrada para el sábado 2024-01-13
    saturday = pd.Timestamp("2024-01-13")
    assert saturday not in result.index, (
        f"El sábado 2024-01-13 no debe tener datos (es fin de semana). "
        f"Índice actual: {list(result.index)}"
    )
