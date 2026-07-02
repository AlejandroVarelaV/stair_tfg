"""
data_pipeline/tasks/finnhub_news.py
=====================================
Módulo de ingesta de noticias financieras desde Finnhub.

Propósito
---------
Segunda fuente de noticias para la Plataforma de Análisis Financiero,
complementaria a AlphaVantage. Finnhub free tier ofrece ~1 año de histórico
y 60 requests/minuto sin límite diario conocido.

A diferencia de AlphaVantage (que devuelve un ``sentiment_score`` propio),
Finnhub free tier no incluye sentiment. El scoring se calcula localmente con
el lexicón Loughran-McDonald (mismo scorer que el módulo ``lm_sentiment.py``).

Flujo de datos
--------------
fetch_finnhub_news()
  └─▶ GET /company-news?symbol=SPY&from=...&to=...
  └─▶ score_text(headline, lexicon) para cada artículo
  └─▶ _upsert_news_raw(records, ...)     [compartido con sentiment.py]
  └─▶ agrega por fecha de mercado T+1
  └─▶ devuelve DataFrame con columnas [news_sentiment_score, news_article_count]

Integración
-----------
``fetch_finnhub_news`` expone el mismo contrato de retorno que
``fetch_news_sentiment`` (AlphaVantage) para que el flow pueda combinarlas
con ``merge_news_sources`` de forma transparente.

``source='finnhub'`` en ``news_sentiment_raw``. La constraint
``UNIQUE(market_ticker, url, source)`` (migración 018) garantiza que el mismo
artículo recogido por AV y Finnhub genere filas independientes.

Heurística de ``relevance_score``
----------------------------------
Finnhub no incluye relevance score por artículo. Se usa la heurística:
  - ``"SPY"`` aparece en el campo ``related`` → 1.0
  - ``symbol=SPY`` es el ticker consultado pero no aparece en ``related`` → 0.8
Documentada como convención del proyecto.
"""

from __future__ import annotations

import logging
from datetime import date, datetime, timedelta
from typing import List, Optional
from zoneinfo import ZoneInfo

import pandas as pd
import requests
from prefect import task

from data_pipeline.tasks.lm_sentiment import load_lm_dictionary, next_trading_day, score_text
from data_pipeline.tasks.sentiment import _upsert_news_raw
from data_pipeline.tasks.utils import (
    ALLOWED_SCHEMAS,
    ALLOWED_TABLES,
    get_secret,
    validate_sql_identifier,
)

logger = logging.getLogger(__name__)

_TZ_UTC = ZoneInfo("UTC")

FINNHUB_BASE_URL: str = "https://finnhub.io/api/v1"

# Ventana de backfill en cold start (días naturales hacia atrás)
FH_BACKFILL_DAYS: int = 30

_EPSILON: float = 1e-6


# =============================================================================
# Helpers internos
# =============================================================================

def _lm_sentiment_score(headline: Optional[str]) -> float:
    """Calcula score LM para un titular en rango [-1, +1].

    Carga el lexicón una vez por proceso (cacheado por ``load_lm_dictionary``).
    Retorna 0.0 si el titular es None, vacío o no contiene palabras financieras.
    """
    lexicon = load_lm_dictionary()
    counts  = score_text(headline, lexicon)
    return (counts["pos_count"] - counts["neg_count"]) / (
        counts["pos_count"] + counts["neg_count"] + _EPSILON
    )


def _relevance_score(article: dict, market_ticker: str) -> float:
    """Heurística de relevance_score para artículos de Finnhub.

    - Si ``market_ticker`` aparece en ``article["related"]`` → 1.0.
    - Si solo está en la consulta pero no en ``related`` → 0.8.
    """
    related_tickers = [
        t.strip() for t in article.get("related", "").split(",") if t.strip()
    ]
    return 1.0 if market_ticker in related_tickers else 0.8


def _fetch_finnhub_range(
    symbol: str,
    from_date: date,
    to_date: date,
    api_key: str,
) -> Optional[List[dict]]:
    """Llama a Finnhub /company-news para un rango de fechas.

    Parameters
    ----------
    symbol:
        Ticker a consultar (p. ej. ``"SPY"``).
    from_date, to_date:
        Rango inclusivo en fechas ISO.
    api_key:
        Token de autenticación de Finnhub.

    Returns
    -------
    list[dict] | None
        Array de artículos o ``None`` si hay error de red / rate limit.
    """
    params = {
        "symbol": symbol,
        "from":   str(from_date),
        "to":     str(to_date),
        "token":  api_key,
    }
    try:
        resp = requests.get(
            f"{FINNHUB_BASE_URL}/company-news",
            params=params,
            timeout=30,
        )
    except requests.RequestException as exc:
        logger.warning(
            "[%s] Finnhub error de red (%s→%s): %s",
            symbol, from_date, to_date, exc,
        )
        return None

    if resp.status_code == 429:
        logger.warning(
            "[%s] Finnhub rate limit (429) para rango %s→%s.",
            symbol, from_date, to_date,
        )
        return None

    try:
        resp.raise_for_status()
        data = resp.json()
    except Exception as exc:
        logger.warning(
            "[%s] Finnhub respuesta inválida (%s→%s): %s",
            symbol, from_date, to_date, exc,
        )
        return None

    # Finnhub puede devolver un dict con mensaje de error en lugar de array
    if isinstance(data, dict):
        err = data.get("error", "")
        if "API limit" in err or "limit reached" in err.lower():
            logger.warning(
                "[%s] Finnhub API limit message: %s", symbol, err,
            )
            return None
        logger.warning(
            "[%s] Finnhub respuesta inesperada (dict en lugar de array): %s",
            symbol, err or data,
        )
        return None

    if not data:
        logger.info(
            "[%s] Finnhub devolvió lista vacía para %s→%s.",
            symbol, from_date, to_date,
        )

    return data


def _parse_finnhub_articles(
    articles: List[dict],
    market_ticker: str,
) -> List[dict]:
    """Transforma artículos de Finnhub al schema de ``news_sentiment_raw``.

    Parameters
    ----------
    articles:
        Array crudo de la respuesta de Finnhub /company-news.
    market_ticker:
        Ticker de mercado normalizado (p. ej. ``"SPY"``).

    Returns
    -------
    list[dict]
        Registros listos para ``_upsert_news_raw``.
    """
    records: List[dict] = []

    for art in articles:
        url       = art.get("url", "")
        headline  = art.get("headline", "") or ""
        ts_unix   = art.get("datetime")
        related   = art.get("related", "")

        if not url or not ts_unix:
            continue

        try:
            published_at = datetime.fromtimestamp(int(ts_unix), tz=_TZ_UTC)
        except (ValueError, TypeError, OSError):
            logger.debug("[%s] Timestamp inválido: %s. Artículo omitido.", market_ticker, ts_unix)
            continue

        sentiment  = _lm_sentiment_score(headline)
        relevance  = _relevance_score(art, market_ticker)

        # ticker_mentioned: primer ticker en related que no sea vacío, o market_ticker
        related_list = [t.strip() for t in related.split(",") if t.strip()]
        ticker_mentioned = related_list[0] if related_list else market_ticker

        records.append({
            "ticker_mentioned": ticker_mentioned[:20],
            "market_ticker":    market_ticker,
            "published_at":     published_at,
            "title":            headline[:500],
            "url":              url,
            "sentiment_score":  round(sentiment, 4),
            "relevance_score":  round(relevance, 4),
            "source":           "finnhub",
        })

    return records


# =============================================================================
# Tarea principal
# =============================================================================

@task(name="fetch_finnhub_news", retries=2, retry_delay_seconds=30)
def fetch_finnhub_news(
    market_ticker: str = "SPY",
    last_date: Optional[date] = None,
    db_url: Optional[str] = None,
    max_requests: int = 3,
    table: str = "news_sentiment_raw",
    schema: str = "public",
) -> pd.DataFrame:
    """Descarga noticias de Finnhub y devuelve el agregado diario de sentimiento.

    Análoga a ``fetch_news_sentiment`` (AlphaVantage) con el mismo contrato
    de retorno para que el flow pueda combinarlas con ``merge_news_sources``.

    El sentimiento se calcula localmente con el scorer Loughran-McDonald.
    Los artículos se almacenan en ``news_sentiment_raw`` con ``source='finnhub'``.
    La constraint ``UNIQUE(market_ticker, url, source)`` (migración 018)
    permite que el mismo artículo exista como filas independientes de distintas
    fuentes.

    Cobertura histórica: ~1 año en el free tier de Finnhub.

    Parameters
    ----------
    market_ticker:
        Ticker de mercado a consultar. Default ``"SPY"``.
    last_date:
        Último día con datos en BD. ``None`` → backfill desde
        ``today - FH_BACKFILL_DAYS``.
    db_url:
        SQLAlchemy connection URL. Si ``None``, solo devuelve el DataFrame
        sin persistir (útil en tests).
    max_requests:
        Número máximo de llamadas a la API en este run.
        Cada llamada cubre un rango de días (no solo uno).
    table:
        Tabla de destino en ``news_sentiment_raw``.
    schema:
        Schema de la tabla.

    Returns
    -------
    pd.DataFrame
        Columnas: ``news_sentiment_score`` (float), ``news_article_count``
        (int). Índice ``DatetimeIndex`` con nombre ``"date"`` (T+1 anti-leakage).
        Vacío si no hay artículos.
    """
    try:
        fh_api_key = get_secret("finnhub-api-key", "FINNHUB_API_KEY")
    except Exception as exc:
        logger.warning(
            "[FINNHUB] Fallo best-effort: %s. Devolviendo DataFrame vacío.",
            exc,
        )
        return pd.DataFrame()

    if db_url is not None:
        schema = validate_sql_identifier(schema, ALLOWED_SCHEMAS, "schema")
        table  = validate_sql_identifier(table,  ALLOWED_TABLES,  "table")

    # Calcular rango de fechas de backfill
    to_date   = date.today() - timedelta(days=1)
    from_date = (
        date.today() - timedelta(days=FH_BACKFILL_DAYS)
        if last_date is None
        else last_date
    )

    if from_date > to_date:
        logger.info(
            "[%s] Finnhub noticias al día (%s > %s).",
            market_ticker, from_date, to_date,
        )
        return pd.DataFrame()

    all_records: List[dict] = []
    requests_made = 0

    # Dividir el rango en chunks de ~10 días para no saturar en cold-start
    CHUNK_DAYS = 10
    current_from = from_date

    while current_from <= to_date and requests_made < max_requests:
        current_to = min(current_from + timedelta(days=CHUNK_DAYS - 1), to_date)

        articles = _fetch_finnhub_range(
            symbol=market_ticker,
            from_date=current_from,
            to_date=current_to,
            api_key=fh_api_key,
        )
        requests_made += 1

        if articles is None:
            logger.warning(
                "[%s] Finnhub falló para %s→%s. Deteniendo backfill.",
                market_ticker, current_from, current_to,
            )
            break

        records = _parse_finnhub_articles(articles, market_ticker)
        all_records.extend(records)

        logger.info(
            "[%s] Finnhub %s→%s: %d artículos raw, %d tras parseo.",
            market_ticker, current_from, current_to, len(articles), len(records),
        )
        current_from = current_to + timedelta(days=1)

    if not all_records:
        logger.info(
            "[%s] Finnhub: sin artículos válidos tras %d llamadas.",
            market_ticker, requests_made,
        )
        return pd.DataFrame()

    # Persistir en BD (si se proporcionó db_url)
    if db_url is not None:
        _upsert_news_raw(all_records, db_url, schema, table)

    # Agregar por fecha de mercado T+1 bursátil (DT-SENT-08 fix).
    # next_trading_day() garantiza que viernes → lunes (no sábado).
    df_raw = pd.DataFrame(all_records)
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
        "[%s] Finnhub news sentiment: %d días, %d artículos únicos, %d llamadas API",
        market_ticker, len(agg), df_raw["url"].nunique(), requests_made,
    )
    return agg
