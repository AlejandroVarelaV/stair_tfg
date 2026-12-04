"""
data_pipeline/tasks/sentiment.py
=================================
Módulo de señales de sentimiento para la Plataforma de Análisis Financiero.

Propósito
---------
Enriquecer el DataFrame de features de mercado con dos señales de sentimiento
complementarias que capturan el estado emocional del mercado desde distintos
ángulos:

  1. **Sentimiento VIX** (miedo implícito del mercado)
     Fuente: FRED — serie VIXCLS (VIX diario de cierre).
     El valor crudo se normaliza con una z-score rodante de 252 días hábiles
     y se invierte de signo para que valores positivos representen calma y
     negativos representen miedo elevado. El resultado se recorta al rango
     [-VIX_SENTIMENT_CLAMP, +VIX_SENTIMENT_CLAMP] para evitar outliers.
     Durante el período de calentamiento (primeros ~30 días de cada ticker)
     vix_sentiment es NULL (no 0.0), para no contaminar la señal.

  2. **Sentimiento de noticias** (señal textual de corto plazo)
     Fuente: AlphaVantage News & Sentiment API.
     Por cada día pendiente de ingesta se descarga un lote de noticias del
     rango 09:30–16:00 ET (hora Este, zona horaria correcta de AV).
     El score diario es la media ponderada por relevance_score de los
     artículos con relevance >= NEWS_RELEVANCE_MIN.
     El número de días que se procesan por ejecución está controlado por
     ``max_av_requests``; en un servidor frío hace backfill progresivo
     hasta cubrir los últimos 30 días (o el límite de cuota, lo primero).
     Los artículos raw se persisten en ``news_sentiment_raw`` para auditoría.

Flujo de datos
--------------
fetch_vix_data()        ─┐
                          ├─▶ merge_sentiment() ─▶ features enriquecidas
fetch_news_sentiment()  ─┘

Deuda técnica
-------------
DT-SENT-01  Mejora futura: sustituir el scoring de AlphaVantage por un modelo
            FinBERT propio entrenado sobre titulares financieros en inglés,
            aplicado directamente sobre RSS de Reuters / Financial Times.
            La arquitectura FinBERT (BERT fine-tuned en corpus financiero)
            ofrece mayor precisión que scores genéricos de terceros.
            Ref: Araci, D. (2019). FinBERT: Financial Sentiment Analysis
            with Pre-trained Language Models. arXiv:1908.10063.

DT-SENT-02  El bucle de backfill itera días naturales (incluye sábados y
            domingos). AlphaVantage no publica noticias en la ventana
            09:30–16:00 ET los fines de semana, por lo que esas llamadas
            consumen cuota sin obtener señal útil (~27 % del presupuesto
            diario con plan gratuito de 5 req/día y ventana de 30 días).
            Mejora: filtrar con ``current.weekday() < 5`` en el bucle de
            construcción de ``days_to_fetch``.
"""

from __future__ import annotations

import logging
from datetime import date, datetime, timedelta
from typing import Dict, List, Optional
from zoneinfo import ZoneInfo  # F6: timestamps AV son ET, no UTC

import pandas as pd
import requests
from fredapi import Fred
from prefect import task
from sqlalchemy import create_engine, text

# F1 + advertencia de auditoría: todos los helpers compartidos viven en
# data_pipeline.tasks.utils (fuente de verdad única — §8.1).
# get_secret se importa desde aquí; no existe import duplicado con data_pipeline.utils.
from data_pipeline.tasks.lm_sentiment import next_trading_day
from data_pipeline.tasks.utils import (
    ALLOWED_SCHEMAS,
    ALLOWED_TABLES,
    get_secret,
    validate_sql_identifier,
)

logger = logging.getLogger(__name__)

# F6: zona horaria correcta para los timestamps de AlphaVantage (hora Este)
_TZ_ET = ZoneInfo("America/New_York")

# =============================================================================
# Constantes del módulo
# =============================================================================

# F7: sincronizado con settings.yaml (TSLA y AVGO en lugar de GOOG y JPM).
# COMPONENT_TICKERS es la constante de módulo; en producción el pipeline
# pasa los tickers desde settings.yaml como argumento, por lo que esta
# constante sirve como documentación de referencia y para tests unitarios.
COMPONENT_TICKERS: List[str] = [
    "AAPL",   # Apple Inc.
    "MSFT",   # Microsoft Corporation
    "NVDA",   # NVIDIA Corporation
    "AMZN",   # Amazon.com Inc.
    "META",   # Meta Platforms Inc.
    "GOOGL",  # Alphabet Inc. (Class A)
    "TSLA",   # Tesla Inc.               ← settings.yaml
    "AVGO",   # Broadcom Inc.            ← settings.yaml
    "BRK.B",  # Berkshire Hathaway Inc. (Class B)
    "LLY",    # Eli Lilly and Company
]

# Base URL de la API de News & Sentiment de AlphaVantage.
AV_NEWS_BASE_URL: str = "https://www.alphavantage.co/query"

# ID de la serie temporal del VIX en FRED (Federal Reserve Economic Data).
VIX_SERIES_ID: str = "VIXCLS"

# Ventana rodante (en días hábiles) para la z-score de normalización del VIX.
# 252 ≈ número de días de mercado abierto en un año natural.
VIX_SENTIMENT_WINDOW: int = 252

# Valor de recorte (clamp) para vix_sentiment tras la normalización.
VIX_SENTIMENT_CLAMP: float = 3.0

# Umbral mínimo de relevance_score para incluir un artículo en el agregado.
NEWS_RELEVANCE_MIN: float = 0.1

# Ventana máxima de backfill para la primera carga de noticias (días).
# Si el servidor arranca en frío (last_date=None), la función intenta
# recuperar hasta este número de días pasados, limitado por max_av_requests.
NEWS_BACKFILL_DAYS: int = 30


# =============================================================================
# Helpers internos
# =============================================================================

def _fetch_one_day_av(
    fetch_date: Optional[date],
    tickers_str: str,
    av_api_key: str,
    market_ticker: str,
    historical_mode: bool = False,
) -> Optional[dict]:
    """Realiza una llamada a AlphaVantage NEWS_SENTIMENT.

    Opera en dos modos controlados por ``historical_mode``:

    **Modo operativo** (``historical_mode=False``, default):
      Sin ``time_from``/``time_to``. Devuelve hasta 1000 artículos recientes
      con ``sort=LATEST``. Compatible con el free tier de AlphaVantage.
      ``fetch_date`` se ignora en este modo (se filtra por fecha en Python
      tras recibir la respuesta). ``tickers_str`` debe ser ``"SPY"`` para
      evitar restricciones adicionales.

    **Modo histórico** (``historical_mode=True``):
      Usa ``time_from``/``time_to`` para restringir la ventana a 09:30–16:00 ET
      del día ``fetch_date``. Requiere un plan AlphaVantage Premium —
      el free tier devuelve ``feed=[]`` silenciosamente para fechas históricas
      (confirmado empíricamente en ``scripts/diagnostics/probe_alphavantage_news.py``
      Test 2, 2026-05-30). Documentado como DT-SENT-08.

    Parameters
    ----------
    fetch_date:
        Día objetivo. Requerido en ``historical_mode=True``; ignorado en ``False``.
    tickers_str:
        Cadena de tickers separados por coma. En modo operativo usar ``"SPY"``.
    av_api_key:
        API key de AlphaVantage.
    market_ticker:
        Ticker de mercado; solo se usa para mensajes de log.
    historical_mode:
        Si ``True``, envía ``time_from``/``time_to`` (modo Premium). Default ``False``.

    Returns
    -------
    dict | None
        JSON de respuesta con clave ``"feed"`` si la llamada fue exitosa,
        o ``None`` si AV devolvió un rate-limit (Information / Note) o la
        respuesta no contenía ``"feed"``. En ese caso el bucle debe detenerse.

    Raises
    ------
    RuntimeError
        Si ocurre un error de red (``requests.RequestException``).
    """
    if historical_mode:
        # F6: AV publica los timestamps en hora Este (ET/EDT)
        time_from = f"{fetch_date.strftime('%Y%m%d')}T0930"  # type: ignore[union-attr]
        time_to   = f"{fetch_date.strftime('%Y%m%d')}T1600"  # type: ignore[union-attr]
        params: dict = {
            "function":  "NEWS_SENTIMENT",
            "tickers":   tickers_str,
            "time_from": time_from,
            "time_to":   time_to,
            "limit":     "200",
            "sort":      "RELEVANCE",
            "apikey":    av_api_key,
        }
    else:
        # DT-SENT-08: free tier silently returns feed=[] with time_from for
        # historical dates. Operational mode omits time filters and lets AV
        # return the rolling recent window (~30 days, up to 1000 articles).
        params = {
            "function": "NEWS_SENTIMENT",
            "tickers":  tickers_str,
            "limit":    "1000",
            "sort":     "LATEST",
            "apikey":   av_api_key,
        }

    try:
        response = requests.get(AV_NEWS_BASE_URL, params=params, timeout=30)
        response.raise_for_status()
        data = response.json()
    except requests.RequestException as exc:
        raise RuntimeError(
            f"[{market_ticker}] Error de red al consultar AlphaVantage "
            f"(fecha: {fetch_date}): {exc}"
        ) from exc

    if "Information" in data:
        logger.warning(
            "[%s] AlphaVantage rate limit (Information) en %s: %s. "
            "Deteniendo backfill.",
            market_ticker, fetch_date, data["Information"],
        )
        return None

    if "Note" in data:
        logger.warning(
            "[%s] AlphaVantage rate limit (Note) en %s: %s. "
            "Deteniendo backfill.",
            market_ticker, fetch_date, data["Note"],
        )
        return None

    if "feed" not in data:
        logger.warning(
            "[%s] Respuesta de AlphaVantage sin clave 'feed' para %s. "
            "Claves recibidas: %s.",
            market_ticker, fetch_date, list(data.keys()),
        )
        return None

    if not data["feed"] and "Information" not in data and "Note" not in data:
        logger.warning(
            "[%s] AlphaVantage devolvió feed vacío sin mensaje de error "
            "para %s — probable restricción del plan free para los "
            "parámetros enviados (ver DT-SENT-08).",
            market_ticker, fetch_date or "N/A",
        )

    return data


def _parse_articles(
    data: dict,
    component_tickers: List[str],
    market_ticker: str,
) -> List[dict]:
    """Extrae y filtra los artículos relevantes de la respuesta de AV.

    Parameters
    ----------
    data:
        JSON de AV con clave ``"feed"``.
    component_tickers:
        Lista de tickers válidos. Los artículos que no mencionen ninguno
        de ellos se descartan.
    market_ticker:
        Ticker de mercado; solo para mensajes de log.

    Returns
    -------
    List[dict]
        Lista de registros listos para insertar en ``news_sentiment_raw``.
    """
    raw_records: List[dict] = []

    for article in data.get("feed", []):
        title         = article.get("title", "")
        url           = article.get("url", "")
        published_str = article.get("time_published", "")

        try:
            # F6: AV publica en hora Este — se almacena con tzinfo correcto
            published_at = datetime.strptime(published_str, "%Y%m%dT%H%M%S")
            published_at = published_at.replace(tzinfo=_TZ_ET)
        except ValueError:
            logger.debug(
                "[%s] Timestamp con formato inesperado: '%s'. Artículo omitido.",
                market_ticker, published_str,
            )
            continue

        for ts in article.get("ticker_sentiment", []):
            ticker_mentioned = ts.get("ticker", "")
            if ticker_mentioned not in component_tickers:
                continue

            try:
                score     = float(ts.get("ticker_sentiment_score", 0))
                relevance = float(ts.get("relevance_score", 0))
            except (TypeError, ValueError):
                continue

            if relevance < NEWS_RELEVANCE_MIN:
                continue

            raw_records.append({
                "ticker_mentioned": ticker_mentioned,
                "market_ticker":    market_ticker,
                "published_at":     published_at,
                "title":            title[:500],
                "url":              url,
                "sentiment_score":  score,
                "relevance_score":  relevance,
                "source":           "alphavantage",
            })

    return raw_records


# =============================================================================
# Shared persistence helper (used by sentiment.py and finnhub_news.py)
# =============================================================================

def _upsert_news_raw(
    records: List[dict],
    db_url: str,
    schema: str = "public",
    table: str = "news_sentiment_raw",
) -> None:
    """Inserta o actualiza artículos raw en ``{schema}.{table}``.

    Utiliza upsert con ``ON CONFLICT (market_ticker, url, source)`` para que
    el mismo artículo de dos fuentes distintas genere filas independientes
    (observaciones independientes con sus propios scores), mientras que la
    re-ingesta del mismo (market_ticker, url, source) actualiza el score.

    Esta función es compartida por ``fetch_news_sentiment`` (AlphaVantage) y
    ``fetch_finnhub_news`` (Finnhub), garantizando consistencia de schema y
    evitando duplicación de lógica.

    Parameters
    ----------
    records:
        Lista de dicts con las claves de ``news_sentiment_raw``.
    db_url:
        SQLAlchemy connection URL.
    schema:
        Schema de destino (validado externamente por la función llamante).
    table:
        Tabla de destino (validada externamente por la función llamante).
    """
    if not records:
        return

    upsert_sql = text(f"""
        INSERT INTO {schema}.{table} (
            ticker_mentioned, market_ticker, published_at,
            title, url, sentiment_score, relevance_score, source
        ) VALUES (
            :ticker_mentioned, :market_ticker, :published_at,
            :title, :url, :sentiment_score, :relevance_score, :source
        )
        ON CONFLICT (market_ticker, url, source) DO UPDATE SET
            sentiment_score = EXCLUDED.sentiment_score,
            relevance_score = EXCLUDED.relevance_score,
            fetched_at      = NOW()
    """)

    engine = create_engine(db_url, pool_pre_ping=True)
    try:
        with engine.begin() as conn:
            conn.execute(upsert_sql, records)
    finally:
        engine.dispose()


# =============================================================================
# Funciones principales
# =============================================================================

@task(name="fetch_vix_data", retries=3, retry_delay_seconds=60)
def fetch_vix_data(
    last_dates: Dict[str, Optional[date]],
    start_date_fallback: str = "2000-01-01",
) -> pd.DataFrame:
    """Descarga la serie histórica del VIX desde FRED.

    Obtiene los valores de cierre diarios del VIX (serie VIXCLS) para el
    rango de fechas pendiente de ingesta. La fecha de inicio se deduce del
    mínimo de ``last_dates``; si no hay ninguna fecha registrada se usa
    ``start_date_fallback``. La fecha de fin es siempre ``date.today()``.

    La función devuelve únicamente ``vix_close``; el cálculo de
    ``vix_sentiment`` (z-score rodante) se realiza en ``merge_sentiment``
    una vez que el histórico completo está disponible en el DataFrame de
    features.

    Parameters
    ----------
    last_dates:
        Diccionario ``{market_ticker: ultima_fecha_en_bd}``. Los valores
        ``None`` indican que no hay datos previos para ese ticker.
        Se usa el mínimo de los valores no-``None`` para determinar la
        fecha de inicio del fetch (``min + 1 día``).
    start_date_fallback:
        Fecha ISO (``"YYYY-MM-DD"``) usada como inicio si todos los valores
        de ``last_dates`` son ``None``. Por defecto ``"2000-01-01"``.

    Returns
    -------
    pd.DataFrame
        Columna ``vix_close`` (float). Índice ``DatetimeIndex`` con nombre
        ``"date"``. Vacío si no hay datos nuevos que descargar, o si
        ``fredapi`` lanza cualquier excepción al llamar a ``get_series``
        (fallo best-effort: se loguea un warning y se devuelve un
        DataFrame vacío en vez de propagar la excepción, para que un mal
        día de FRED no tumbe el pipeline entero).
    """
    # 1. Resolver rango de fechas
    existing = [d for d in last_dates.values() if d is not None]
    fetch_start = (
        min(existing) + timedelta(days=1) if existing
        else date.fromisoformat(start_date_fallback)
    )
    fetch_end = date.today()

    if fetch_start > fetch_end:
        logger.info(
            "VIX [%s]: ya está al día (fetch_start=%s > fetch_end=%s). "
            "Devolviendo DataFrame vacío.",
            VIX_SERIES_ID, fetch_start, fetch_end,
        )
        return pd.DataFrame()

    # 2. Obtener API key, instanciar cliente FRED y descargar VIX (best-effort)
    try:
        fred_api_key = get_secret("fred-api-key", "FRED_API_KEY")
        fred = Fred(api_key=fred_api_key)
        data = fred.get_series(
            VIX_SERIES_ID,
            observation_start=str(fetch_start),
            observation_end=str(fetch_end),
        )
    except Exception as exc:
        logger.warning(
            "[VIX] Fallo best-effort al obtener '%s' de FRED (%s → %s): %s. "
            "Devolviendo DataFrame vacío.",
            VIX_SERIES_ID, fetch_start, fetch_end, exc,
        )
        return pd.DataFrame()

    data.index = pd.to_datetime(data.index).normalize()
    data.name  = "vix_close"

    # 3. Logging
    logger.info(
        "VIX [%s]: %d obs, %.1f%% NaN",
        VIX_SERIES_ID, data.notna().sum(), data.isna().mean() * 100,
    )

    # 4. Construir y retornar DataFrame
    macro_df = pd.DataFrame({"vix_close": data})
    macro_df.index.name = "date"
    macro_df.index = pd.to_datetime(macro_df.index)
    return macro_df


@task(name="fetch_news_sentiment", retries=2, retry_delay_seconds=30)
def fetch_news_sentiment(
    market_ticker: str,
    component_tickers: List[str],
    last_date: Optional[date],
    db_url: str,
    max_av_requests: int = 1,
    table: str = "news_sentiment_raw",
    schema: str = "public",
    historical_mode: bool = False,
) -> pd.DataFrame:
    """Obtiene y agrega scores de sentimiento de noticias vía AlphaVantage.

    Implementa la regla de timing anti-leakage: las noticias publicadas
    el día T se asignan como señal del día de mercado T+1.

    Opera en dos modos según ``historical_mode``:

    **Modo operativo** (``historical_mode=False``, default):
      Una sola llamada sin ``time_from``/``time_to``. Descarga hasta 1000
      artículos recientes para ``tickers="SPY"`` y filtra por fecha en Python.
      Compatible con el free tier de AlphaVantage. ``max_av_requests=1``
      es suficiente.

    **Modo histórico** (``historical_mode=True``):
      Una llamada por día con ``time_from``/``time_to`` (ventana 09:30–16:00 ET).
      Requiere plan AlphaVantage Premium. El free tier devuelve ``feed=[]``
      silenciosamente para fechas históricas (DT-SENT-08).

    Los artículos raw se persisten vía ``_upsert_news_raw`` en
    ``{schema}.{table}`` con ``ON CONFLICT (market_ticker, url, source)``
    para convivir con otras fuentes (Finnhub) en la misma tabla.

    Parameters
    ----------
    market_ticker:
        Ticker del instrumento de mercado (p. ej. ``"SPY"``).
    component_tickers:
        Tickers de componentes del índice. Usado en modo histórico (truncado
        a 15). En modo operativo se ignora; se consulta directamente ``"SPY"``.
    last_date:
        Último día de mercado con datos en la BD. ``None`` indica primera
        carga; se hace backfill desde ``today - NEWS_BACKFILL_DAYS``.
    db_url:
        SQLAlchemy connection URL de la base de datos de destino.
    max_av_requests:
        Número máximo de llamadas a la API. En modo operativo basta con 1.
        En modo histórico controla cuántos días se procesan por run.
    table:
        Tabla de destino (debe estar en ``ALLOWED_TABLES``).
    schema:
        Schema de la tabla (debe estar en ``ALLOWED_SCHEMAS``).
    historical_mode:
        Si ``True``, usa ``time_from``/``time_to`` por día (Premium).
        Default ``False`` (modo operativo free tier).

    Returns
    -------
    pd.DataFrame
        Columnas: ``news_sentiment_score`` (float), ``news_article_count``
        (int). Índice ``DatetimeIndex`` con nombre ``"date"`` (día T+1
        respecto a la publicación). Vacío si no hay artículos válidos.

    Raises
    ------
    RuntimeError
        Si ``requests`` lanza una ``RequestException`` (red / timeout).
    """
    # 1. Resolver API key
    try:
        av_api_key = get_secret("alphavantage-api-key", "ALPHAVANTAGE_API_KEY")
    except Exception as exc:
        logger.warning(
            "[AV-NEWS][%s] Fallo best-effort: %s. Devolviendo DataFrame vacío.",
            market_ticker, exc,
        )
        return pd.DataFrame()

    # 2. Validar identificadores SQL — F1: importados de utils.py
    schema = validate_sql_identifier(schema, ALLOWED_SCHEMAS, "schema")
    table  = validate_sql_identifier(table,  ALLOWED_TABLES,  "table")

    # ------------------------------------------------------------------
    # 3. Calcular rango de fechas de interés
    #
    #    SEMÁNTICA DE last_date — crítico para no romper el pipeline diario:
    #    last_date es la última fecha OHLCV en BD (p. ej. ayer = 2025-04-16).
    #    Necesitamos las noticias DEL DÍA last_date para construir la señal
    #    del día de mercado last_date+1 (hoy). Por tanto:
    #
    #      backfill_start = last_date        ← noticias del último día OHLCV
    #      backfill_end   = today - 1 = ayer ← día más reciente con datos AV
    # ------------------------------------------------------------------
    backfill_end = date.today() - timedelta(days=1)
    if last_date is None:
        backfill_start = date.today() - timedelta(days=NEWS_BACKFILL_DAYS)
    else:
        backfill_start = last_date

    if backfill_start > backfill_end:
        logger.info(
            "[%s] Noticias al día (backfill_start=%s > backfill_end=%s).",
            market_ticker, backfill_start, backfill_end,
        )
        return pd.DataFrame()

    all_raw_records: List[dict] = []
    requests_made  = 0

    if not historical_mode:
        # ── Modo operativo: una sola llamada, filtrado por fecha en Python ──
        day_data = _fetch_one_day_av(
            fetch_date=None,
            tickers_str="SPY",
            av_api_key=av_api_key,
            market_ticker=market_ticker,
            historical_mode=False,
        )
        requests_made = 1

        if day_data is not None:
            try:
                # Aceptar artículos que mencionan SPY directamente
                records = _parse_articles(day_data, ["SPY"], market_ticker)
                # Filtrar por rango de fechas de interés (backfill_start..backfill_end)
                records = [
                    r for r in records
                    if backfill_start <= r["published_at"].date() <= backfill_end
                ]
                all_raw_records = records
            except Exception as exc:
                logger.warning(
                    "[%s] Error al parsear artículos AV (modo operativo): %s.",
                    market_ticker, exc,
                )

    else:
        # ── Modo histórico: una llamada por día (requiere plan Premium) ──
        # DT-SENT-02: solo lunes–viernes para no consumir cuota en fin de semana.
        days_to_fetch: List[date] = []
        current = backfill_end
        while current >= backfill_start:
            if current.weekday() < 5:
                days_to_fetch.append(current)
            current -= timedelta(days=1)

        tickers_str = ",".join(component_tickers[:15])

        for fetch_date in days_to_fetch:
            if requests_made >= max_av_requests:
                logger.info(
                    "[%s] Cuota de API alcanzada (%d/%d). "
                    "Días pendientes: %d. El próximo run continuará el backfill.",
                    market_ticker, requests_made, max_av_requests,
                    len(days_to_fetch) - requests_made,
                )
                break

            day_data = _fetch_one_day_av(
                fetch_date, tickers_str, av_api_key, market_ticker,
                historical_mode=True,
            )
            requests_made += 1

            if day_data is None:
                break

            try:
                records = _parse_articles(day_data, component_tickers, market_ticker)
            except Exception as exc:
                logger.warning(
                    "[%s] Error al parsear artículos del %s: %s. Día omitido.",
                    market_ticker, fetch_date, exc,
                )
                continue

            all_raw_records.extend(records)

    if not all_raw_records:
        logger.info(
            "[%s] Sin artículos válidos tras %d llamadas a la API.",
            market_ticker, requests_made,
        )
        return pd.DataFrame()

    # ------------------------------------------------------------------
    # 4. Upsert de artículos raw en news_sentiment_raw (auditoría)
    # ------------------------------------------------------------------
    _upsert_news_raw(all_raw_records, db_url, schema, table)

    # ------------------------------------------------------------------
    # 5. Agregar por fecha de mercado (T+1 respecto a la publicación)
    # ------------------------------------------------------------------
    df_raw = pd.DataFrame(all_raw_records)

    # Las noticias del día T se atribuyen al siguiente día bursátil (DT-SENT-03).
    # next_trading_day() garantiza que viernes → lunes (no sábado).
    df_raw["market_date"] = pd.to_datetime(
        df_raw["published_at"].dt.date.map(next_trading_day)
    )

    df_raw["weighted_score"] = df_raw["sentiment_score"] * df_raw["relevance_score"]

    agg = df_raw.groupby("market_date").agg(
        news_sentiment_score=("weighted_score", "sum"),
        total_relevance     =("relevance_score", "sum"),
        news_article_count  =("url", "nunique"),
    )
    agg["news_sentiment_score"] = agg["news_sentiment_score"] / agg["total_relevance"]
    agg = agg.drop(columns=["total_relevance"])
    agg.index = pd.DatetimeIndex(agg.index)
    agg.index.name = "date"

    logger.info(
        "[%s] AV news sentiment: %d días, %d artículos, %d llamadas API",
        market_ticker, len(agg), df_raw["url"].nunique(), requests_made,
    )
    return agg


# F4: retry_delay_seconds requerido por §8.3 del proyecto
@task(name="merge_sentiment", retries=1, retry_delay_seconds=30)
def merge_sentiment(
    featured_data: Dict[str, pd.DataFrame],
    vix_data: pd.DataFrame,
    news_data: pd.DataFrame,
    db_url: Optional[str] = None,
) -> Dict[str, pd.DataFrame]:
    """Combina las señales de sentimiento con el dict de features por ticker.

    Para cada ticker del pipeline aplica, en orden:
      1. LEFT JOIN con ``vix_data`` → ``vix_close`` (ffill hasta 5 días).
      2. Cálculo de ``vix_sentiment`` con z-score rodante de 252 días y
         clamp a ``[-VIX_SENTIMENT_CLAMP, +VIX_SENTIMENT_CLAMP]``.
         El período de calentamiento (primeros ~30 días sin suficiente
         histórico) permanece como NULL, no como 0.0.
         Si ``rolling_std == 0`` (VIX perfectamente constante) solo las
         filas con std==0 reciben vix_sentiment=0; los NaN del período de
         calentamiento no se tocan.
      3. LEFT JOIN con ``news_data`` → ``news_sentiment_score`` y
         ``news_article_count`` (ffill máximo 1 día; ``news_article_count``
         rellena con 0 int cuando no hay noticias).

    Parameters
    ----------
    featured_data:
        Diccionario ``{ticker: DataFrame}`` con el DataFrame de features
        por ticker. Índice ``DatetimeIndex`` con nombre ``"date"``.
    vix_data:
        Salida de ``fetch_vix_data``. Columna ``vix_close``.
    news_data:
        Salida de ``fetch_news_sentiment``. Columnas ``news_sentiment_score``
        y ``news_article_count``.
    db_url:
        Si se pasa, ancla el rolling z-score de ``vix_sentiment`` contra el
        histórico real de ``market_features.vix_close`` (mismo patrón que
        ``compute_vix_features`` / ``macro_features._fetch_vix_context``),
        en vez de calcularlo solo sobre las filas del lote actual.
        Necesario porque con lotes pequeños (cron diario, INGEST_LOOKBACK_DAYS
        días) ``rolling(VIX_SENTIMENT_WINDOW, min_periods=30)`` nunca alcanza
        ``min_periods`` si solo ve el lote — ``vix_sentiment`` saldría NaN
        siempre, con independencia de que ``vix_close`` esté bien.
        ``None`` (por defecto) conserva el comportamiento anterior — usado
        por los tests unitarios, que ya pasan lotes sintéticos de ≥50 filas.

    Returns
    -------
    Dict[str, pd.DataFrame]
        El mismo diccionario con las cuatro columnas de sentimiento añadidas.
    """
    # Cortocircuito si no hay datos de sentimiento
    if vix_data.empty and news_data.empty:
        logger.info("No sentiment data to merge — featured_data sin cambios.")
        return featured_data

    vix_ctx: Dict[str, pd.Series] = {}
    if db_url:
        from data_pipeline.tasks.macro_features import _fetch_vix_context  # noqa: PLC0415
        vix_ctx = _fetch_vix_context(db_url, list(featured_data.keys()))

    for ticker, df in featured_data.items():
        if df.empty:
            logger.debug("[%s] DataFrame vacío — sin cambios.", ticker)
            continue

        # Asegurar DatetimeIndex
        if not isinstance(df.index, pd.DatetimeIndex):
            df.index = pd.DatetimeIndex(df.index)

        # ── VIX: join + ffill ──────────────────────────────────────────
        if not vix_data.empty:
            merged = df.join(vix_data[["vix_close"]], how="left")
            merged["vix_close"] = merged["vix_close"].ffill(limit=5)
        else:
            merged = df.copy()
            merged["vix_close"] = float("nan")

        # ── F3: vix_sentiment con protección correcta contra std=0 ─────
        # La versión anterior usaba fillna(0) condicional, que rellenaba
        # TODOS los NaN de la serie (incluyendo el período de calentamiento)
        # cuando rolling_std era 0 en algún punto.
        # La versión correcta usa .where(rolling_std.ne(0), 0.0):
        # solo las filas donde std==0 reciben vix_sentiment=0;
        # los NaN legítimos del período de calentamiento permanecen NULL.
        #
        # F-INGEST-1: el rolling se calcula sobre `combined_vix` (contexto de
        # BD + lote actual), no solo sobre `merged["vix_close"]` — igual que
        # compute_vix_features. Sin esto, con lotes de pocas filas nunca se
        # alcanza min_periods=30 y vix_sentiment sale NaN siempre.
        ctx_vix = vix_ctx.get(ticker, pd.Series(dtype=float))
        if not ctx_vix.empty:
            combined_vix = (
                pd.concat([ctx_vix, merged["vix_close"]])
                .sort_index()
            )
            combined_vix = combined_vix[~combined_vix.index.duplicated(keep="last")]
        else:
            combined_vix = merged["vix_close"]

        rolling_mean = combined_vix.rolling(VIX_SENTIMENT_WINDOW, min_periods=30).mean()
        rolling_std  = combined_vix.rolling(VIX_SENTIMENT_WINDOW, min_periods=30).std()

        vix_z = -(combined_vix - rolling_mean) / rolling_std
        # Solo donde std==0 el z-score es indefinido → sustituir por 0.0
        # Los NaN del período de calentamiento NO se tocan.
        vix_z = vix_z.where(rolling_std.ne(0), 0.0)
        merged["vix_sentiment"] = (
            vix_z.clip(-VIX_SENTIMENT_CLAMP, VIX_SENTIMENT_CLAMP).reindex(merged.index)
        )

        # ── Noticias: join + ffill ─────────────────────────────────────
        if not news_data.empty:
            merged = merged.join(
                news_data[["news_sentiment_score", "news_article_count"]],
                how="left",
            )
            merged["news_sentiment_score"] = (
                merged["news_sentiment_score"].ffill(limit=1)
            )
            merged["news_article_count"] = (
                merged["news_article_count"].fillna(0).astype(int)
            )
        else:
            merged["news_sentiment_score"] = None
            merged["news_article_count"]   = 0

        logger.info(
            "[%s] Sentiment merged: vix non-null=%d, news non-null=%d",
            ticker,
            merged["vix_close"].notna().sum(),
            merged["news_sentiment_score"].notna().sum(),
        )

        featured_data[ticker] = merged

    return featured_data


def merge_news_sources(
    av_df: pd.DataFrame,
    fh_df: pd.DataFrame,
    gdelt_df: Optional[pd.DataFrame] = None,
) -> pd.DataFrame:
    """Combina los DataFrames de noticias de hasta tres fuentes.

    Calcula una media ponderada diaria de ``news_sentiment_score`` usando
    ``news_article_count`` como peso. Conserva todos los días donde al menos
    una fuente tenga datos (outer join, no inner join).

    Si ``gdelt_df`` es None, el comportamiento es idéntico al de la firma de
    dos fuentes (retrocompatible con tests existentes).

    Parameters
    ----------
    av_df:
        Salida de ``fetch_news_sentiment`` (AlphaVantage). Puede estar vacío.
    fh_df:
        Salida de ``fetch_finnhub_news`` (Finnhub). Puede estar vacío.
    gdelt_df:
        Salida de ``fetch_gdelt_news`` (GDELT). None o vacío → ignorado.

    Returns
    -------
    pd.DataFrame
        Columnas: ``news_sentiment_score`` (float), ``news_article_count``
        (int). Índice ``DatetimeIndex`` con nombre ``"date"``. Vacío si
        todas las fuentes están vacías.
    """
    empty_cols = ["news_sentiment_score", "news_article_count"]

    # Normalizar gdelt_df: None → DataFrame vacío
    gdelt_effective = (
        gdelt_df if (gdelt_df is not None and not gdelt_df.empty) else pd.DataFrame()
    )

    active = [
        df for df in (av_df, fh_df, gdelt_effective) if not df.empty
    ]

    if not active:
        return pd.DataFrame(columns=empty_cols)
    if len(active) == 1:
        return active[0][empty_cols].copy()

    # Outer join de todas las fuentes activas con sufijos únicos
    suffixes = ["_av", "_fh", "_gd"]
    sources_with_suffix = list(zip(
        [av_df, fh_df, gdelt_effective], suffixes
    ))

    combined = None
    active_suffixes = []
    for df, suffix in sources_with_suffix:
        if df.empty:
            continue
        labeled = df[empty_cols].add_suffix(suffix)
        active_suffixes.append(suffix)
        combined = labeled if combined is None else combined.join(labeled, how="outer")

    total_count = pd.Series(0.0, index=combined.index)
    weighted_sum = pd.Series(0.0, index=combined.index)

    for suffix in active_suffixes:
        count_col = f"news_article_count{suffix}"
        score_col = f"news_sentiment_score{suffix}"
        count  = combined[count_col].fillna(0)
        score  = combined[score_col].fillna(0)
        weighted_sum += score * count
        total_count  += count

    combined["news_article_count"]   = total_count.astype(int)
    combined["news_sentiment_score"] = (
        weighted_sum / total_count.where(total_count > 0, 1)
    )

    av_count   = int(av_df["news_article_count"].sum())   if not av_df.empty   else 0
    fh_count   = int(fh_df["news_article_count"].sum())   if not fh_df.empty   else 0
    gd_count   = int(gdelt_effective["news_article_count"].sum()) if not gdelt_effective.empty else 0
    logger.info(
        "merge_news_sources: %d días combinados (AV=%d, FH=%d, GDELT=%d)",
        len(combined), av_count, fh_count, gd_count,
    )
    return combined[empty_cols]
