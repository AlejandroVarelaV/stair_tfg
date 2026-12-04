"""
data_pipeline/tasks/gdelt_news.py
===================================
Tercera fuente de noticias: GDELT 2.0 Global Knowledge Graph vía BigQuery.

Propósito
---------
Backfill histórico de señal de sentimiento desde 2015 hasta hoy, complementando
las otras dos fuentes (AlphaVantage: ~30 días recientes; Finnhub: ~1 año reciente).

La metodología GDELT es complementaria a las otras dos fuentes:
- AlphaVantage: NLP propietario sobre artículos completos
- Finnhub: scorer Loughran-McDonald sobre titulares
- GDELT: tone analysis lingüístico masivo (V2Tone avgTone) sobre artículos
  filtrados por fuente financiera y tema económico

Flujo de datos
--------------
fetch_gdelt_news()
  └─▶ estimate_query_cost() [dry-run previo al scan real]
  └─▶ BigQuery SELECT sobre gdelt-bq.gdeltv2.gkg_partitioned
  └─▶ normalize_gdelt_tone() para cada artículo
  └─▶ extract_title_from_extras() best-effort
  └─▶ _relevance_score_gdelt() heurística
  └─▶ _upsert_news_raw() [compartido con sentiment.py y finnhub_news.py]
  └─▶ agrega por fecha de mercado T+1
  └─▶ devuelve DataFrame con columnas [news_sentiment_score, news_article_count]

Constraint de coste
-------------------
Cada llamada ejecuta primero un dry-run de BigQuery. Si el coste estimado
supera ``max_bytes_billed``, lanza ``GdeltCostExceededError`` antes de
consumir cuota real. Esto protege el free tier de 1 TB/mes ante errores de
configuración (rango de fechas incorrecto, partition filter ausente, etc.).

IMPORTANTE: El SQL siempre incluye filtros ``_PARTITIONTIME``. Queries sin
este filtro escanearían el dataset completo (~6 TB) consumiendo el free tier
mensual de un solo golpe.

Integración
-----------
``fetch_gdelt_news`` expone el mismo contrato de retorno que
``fetch_news_sentiment`` (AlphaVantage) y ``fetch_finnhub_news`` (Finnhub)
para que el flow pueda combinarlas con ``merge_news_sources``.

``source='gdelt'`` en ``news_sentiment_raw``. La constraint
``UNIQUE(market_ticker, url, source)`` (migración 018) garantiza idempotencia.
"""

from __future__ import annotations

import logging
import os
import re
from datetime import date, datetime, timedelta
from typing import List, Optional
from zoneinfo import ZoneInfo

import pandas as pd
from prefect import task

from data_pipeline.tasks.lm_sentiment import next_trading_day
from data_pipeline.tasks.sentiment import _upsert_news_raw
from data_pipeline.tasks.utils import (
    ALLOWED_SCHEMAS,
    ALLOWED_TABLES,
    validate_sql_identifier,
)

logger = logging.getLogger(__name__)

_TZ_UTC = ZoneInfo("UTC")

GKG_TABLE: str = "gdelt-bq.gdeltv2.gkg_partitioned"

# Fuentes financieras de alta calidad (default; se puede sobreescribir desde settings)
_DEFAULT_FINANCIAL_SOURCES: List[str] = [
    "reuters.com", "bloomberg.com", "wsj.com", "ft.com",
    "marketwatch.com", "cnbc.com", "nytimes.com", "forbes.com",
    "businessinsider.com", "seekingalpha.com", "barrons.com",
    "investors.com", "thestreet.com", "morningstar.com",
    "fool.com", "zerohedge.com", "yahoo.com",
]

# Dominios top-tier para relevance_score +0.2
_TOP_TIER_SOURCES: frozenset = frozenset({
    "reuters.com", "bloomberg.com", "wsj.com", "ft.com",
})

# Regex para extraer título del campo Extras
_PAGE_TITLE_RE = re.compile(r"<PAGE_TITLE>(.*?)</PAGE_TITLE>", re.DOTALL)

_EPSILON: float = 1e-6

# Query principal sobre GDELT GKG v2.
# CRÍTICO: _PARTITIONTIME siempre presente para evitar full-table scan (~6 TB).
# Los parámetros @start_date/@end_date/@financial_sources son inyectados como
# QueryParameters — nunca se concatenan en el string para evitar injection y
# para que BigQuery pueda cachear el plan de la query.
_GKG_QUERY: str = """
SELECT
  SAFE.PARSE_TIMESTAMP('%Y%m%d%H%M%S', CAST(DATE AS STRING)) AS published_at,
  DocumentIdentifier AS url,
  SourceCommonName   AS source_publisher,
  V2Themes           AS themes,
  SAFE_CAST(SPLIT(V2Tone, ',')[SAFE_OFFSET(0)] AS FLOAT64) AS avg_tone,
  SAFE_CAST(SPLIT(V2Tone, ',')[SAFE_OFFSET(6)] AS FLOAT64) AS word_count,
  V2Organizations    AS orgs,
  Extras
FROM `gdelt-bq.gdeltv2.gkg_partitioned`
WHERE _PARTITIONTIME >= TIMESTAMP(@start_date)
  AND _PARTITIONTIME <  TIMESTAMP(@end_date)
  AND SourceCommonName IN UNNEST(@financial_sources)
  AND (
    V2Themes LIKE '%ECON_STOCKMARKET%'
    OR V2Themes LIKE '%BUS_STOCK_MARKET%'
    OR V2Organizations LIKE '%S&P 500%'
    OR V2Organizations LIKE '%Standard & Poor%'
  )
"""


# =============================================================================
# Excepción de coste
# =============================================================================

class GdeltCostExceededError(RuntimeError):
    """Lanzada cuando el dry-run estima un coste superior a max_bytes_billed."""


# =============================================================================
# Helpers de normalización y scoring
# =============================================================================

def normalize_gdelt_tone(avg_tone: float) -> float:
    """Normaliza GDELT avgTone de [-15,+15] (rango práctico) a [-1,+1].

    GDELT V2Tone[0] es ``(positive_words - negative_words) / total_words × 100``.
    Teóricamente ∈ [-100, +100], pero >99% de artículos caen en [-15, +15] según
    el codebook. Dividir por 10 (no 15) preserva la señal en el centro sin
    comprimir demasiado los valores moderados.
    """
    return max(-1.0, min(1.0, avg_tone / 10.0))


def extract_title_from_extras(extras: Optional[str]) -> Optional[str]:
    """Extrae título del campo Extras si contiene <PAGE_TITLE>...</PAGE_TITLE>.

    GDELT no tiene campo de título explícito (DT-SENT-07). Presencia estimada:
    ~20-40% de artículos. Si no hay título, devuelve None y el artículo se
    persiste con ``title=NULL`` — no se descarta.
    """
    if not extras:
        return None
    m = _PAGE_TITLE_RE.search(extras)
    if not m:
        return None
    title = m.group(1).strip()
    return title[:500] if title else None


def _relevance_score_gdelt(
    themes: Optional[str],
    orgs: Optional[str],
    source_publisher: Optional[str],
) -> float:
    """Heurística de relevancia para artículos GDELT (rango [0, 1]).

    Pesos:
      +0.5  si V2Themes contiene un tema económico de la lista
      +0.3  si V2Organizations menciona S&P, Standard & Poor, SPDR o Wall Street
      +0.2  si SourceCommonName es un medio top-tier (Reuters, Bloomberg, WSJ, FT)

    El resultado se clipea a 1.0.
    """
    score = 0.0
    themes_str = themes or ""
    orgs_str   = orgs or ""

    economic_themes = {"ECON_STOCKMARKET", "BUS_STOCK_MARKET", "ECON_MONETARY_RELATIONS"}
    if any(t in themes_str for t in economic_themes):
        score += 0.5

    sp500_terms = {"S&P 500", "Standard & Poor", "SPDR", "Wall Street"}
    if any(t in orgs_str for t in sp500_terms):
        score += 0.3

    if (source_publisher or "") in _TOP_TIER_SOURCES:
        score += 0.2

    return min(1.0, score)


# =============================================================================
# Cost guard (dry-run BigQuery)
# =============================================================================

def estimate_query_cost(
    client: "bigquery.Client",  # type: ignore[name-defined]  # noqa: F821
    sql: str,
    params: list,
) -> int:
    """Dry-run de BigQuery: devuelve bytes que serían procesados sin ejecutar.

    No consume cuota real. Lanza excepción si el cliente BigQuery falla
    (credenciales, proyecto, etc.) para que el llamante pueda decidir cómo
    manejar el error.
    """
    try:
        from google.cloud import bigquery  # importación lazy — opcional en tests
    except ImportError as exc:
        raise ImportError(
            "google-cloud-bigquery no está instalado. "
            "Ejecuta: pip install google-cloud-bigquery"
        ) from exc

    job_config = bigquery.QueryJobConfig(
        dry_run=True,
        use_query_cache=False,
        query_parameters=params,
    )
    job = client.query(sql, job_config=job_config)
    return job.total_bytes_processed


# =============================================================================
# Inicialización del cliente BigQuery
# =============================================================================

def _get_bq_client(project_id: Optional[str] = None):
    """Crea y devuelve un cliente BigQuery.

    El project se resuelve en orden: argumento > GOOGLE_CLOUD_PROJECT env var.
    Las credenciales vienen de GOOGLE_APPLICATION_CREDENTIALS (service account JSON).
    """
    try:
        from google.cloud import bigquery
    except ImportError as exc:
        raise ImportError(
            "google-cloud-bigquery no está instalado. "
            "Ejecuta: pip install google-cloud-bigquery"
        ) from exc

    resolved_project = project_id or os.environ.get("GOOGLE_CLOUD_PROJECT")
    return bigquery.Client(project=resolved_project)


# =============================================================================
# Conversión de resultado BQ a registros para news_sentiment_raw
# =============================================================================

def _bq_rows_to_records(
    rows: pd.DataFrame,
    market_ticker: str,
    financial_sources: List[str],
) -> List[dict]:
    """Transforma el DataFrame de BigQuery al schema de ``news_sentiment_raw``."""
    records: List[dict] = []

    for _, row in rows.iterrows():
        url          = row.get("url") or ""
        published_at = row.get("published_at")
        avg_tone_raw = row.get("avg_tone")

        if not url or published_at is None or pd.isna(published_at):
            continue

        # Asegurar que published_at es timezone-aware (BigQuery devuelve UTC)
        if isinstance(published_at, pd.Timestamp):
            if published_at.tzinfo is None:
                published_at = published_at.tz_localize("UTC")
        elif isinstance(published_at, datetime):
            if published_at.tzinfo is None:
                published_at = published_at.replace(tzinfo=_TZ_UTC)
        else:
            continue

        if avg_tone_raw is None or pd.isna(avg_tone_raw):
            avg_tone_raw = 0.0

        sentiment    = normalize_gdelt_tone(float(avg_tone_raw))
        themes       = row.get("themes") or ""
        orgs         = row.get("orgs") or ""
        src_pub      = row.get("source_publisher") or ""
        relevance    = _relevance_score_gdelt(themes, orgs, src_pub)
        title        = extract_title_from_extras(row.get("Extras"))

        records.append({
            "ticker_mentioned": "SPY",
            "market_ticker":    market_ticker,
            "published_at":     published_at,
            "title":            title,
            "url":              url[:2048],
            "sentiment_score":  round(sentiment, 4),
            "relevance_score":  round(relevance, 4),
            "source":           "gdelt",
        })

    return records


# =============================================================================
# Tarea principal
# =============================================================================

@task(name="fetch_gdelt_news", description="Fetch GDELT GKG via BigQuery")
def fetch_gdelt_news(
    market_ticker: str = "SPY",
    start_date: Optional[date] = None,
    end_date: Optional[date] = None,
    db_url: Optional[str] = None,
    max_bytes_billed: int = 50_000_000_000,
    financial_sources: Optional[List[str]] = None,
    table: str = "news_sentiment_raw",
    schema: str = "public",
    bq_project: Optional[str] = None,
) -> pd.DataFrame:
    """Descarga noticias de GDELT vía BigQuery y devuelve el agregado diario.

    Análoga a ``fetch_news_sentiment`` (AlphaVantage) y ``fetch_finnhub_news``
    con el mismo contrato de retorno para que el flow pueda combinarlas con
    ``merge_news_sources``.

    El sentimiento viene del campo V2Tone[0] (avgTone) normalizado a [-1, +1].
    Los artículos se almacenan en ``news_sentiment_raw`` con ``source='gdelt'``.

    Parameters
    ----------
    market_ticker:
        Ticker de mercado. Default ``"SPY"``.
    start_date:
        Inicio del rango (inclusive). None → hoy - 7 días.
    end_date:
        Fin del rango (exclusivo para el partition filter). None → hoy.
    db_url:
        SQLAlchemy URL. Si None, no persiste (útil en tests).
    max_bytes_billed:
        Umbral de bytes estimados. Si el dry-run supera este valor, lanza
        ``GdeltCostExceededError``. Default 50 GB (suficiente para 7 días).
    financial_sources:
        Lista de dominios a filtrar. None → usa ``_DEFAULT_FINANCIAL_SOURCES``.
    table:
        Tabla de destino.
    schema:
        Schema de la tabla.
    bq_project:
        Project ID de GCP. None → lee ``GOOGLE_CLOUD_PROJECT`` del entorno.

    Returns
    -------
    pd.DataFrame
        Columnas: ``news_sentiment_score`` (float), ``news_article_count``
        (int). Índice ``DatetimeIndex`` con nombre ``"date"`` (T+1 anti-leakage).
        Vacío si no hay artículos en el rango.
    """
    if db_url is not None:
        schema = validate_sql_identifier(schema, ALLOWED_SCHEMAS, "schema")
        table  = validate_sql_identifier(table,  ALLOWED_TABLES,  "table")

    # Rango de fechas por defecto: últimos 7 días
    effective_end   = end_date   or date.today()
    effective_start = start_date or (effective_end - timedelta(days=7))

    if effective_start >= effective_end:
        logger.info(
            "[GDELT][%s] Rango vacío (%s >= %s). Devolviendo DataFrame vacío.",
            market_ticker, effective_start, effective_end,
        )
        return pd.DataFrame()

    sources = financial_sources or _DEFAULT_FINANCIAL_SOURCES

    try:
        from google.cloud import bigquery
        client = _get_bq_client(bq_project)

        # Construir parámetros BQ
        bq_params = [
            bigquery.ScalarQueryParameter("start_date", "STRING", str(effective_start)),
            bigquery.ScalarQueryParameter("end_date",   "STRING", str(effective_end)),
            bigquery.ArrayQueryParameter("financial_sources", "STRING", sources),
        ]

        # Cost guard: dry-run antes de la query real
        estimated_bytes = estimate_query_cost(client, _GKG_QUERY, bq_params)
        logger.info(
            "[GDELT][%s] Dry-run: %.2f GB estimados para %s → %s.",
            market_ticker, estimated_bytes / 1e9, effective_start, effective_end,
        )

    except Exception as exc:
        logger.warning(
            "[GDELT][%s] Fallo best-effort (credenciales o red durante el dry-run): %s. "
            "Devolviendo DataFrame vacío.",
            market_ticker, exc,
        )
        return pd.DataFrame()

    # Este guardarrail protege gasto real en BigQuery (ya hubo dos meses de
    # sobrecoste por una query sin partition filter). A diferencia de los
    # fallos de credenciales/red de arriba, un coste excesivo NO es
    # best-effort: se lanza para que quede constancia explícita de que
    # GDELT se saltó esta ejecución por presupuesto, en vez de devolver un
    # DataFrame vacío indistinguible de "no hay artículos". El llamante en
    # el flow (daily_pipeline.py) captura esta excepción y la trata como
    # fallo aislado de la tarea — no tumba el pipeline diario.
    if estimated_bytes > max_bytes_billed:
        msg = (
            f"[GDELT][{market_ticker}] Dry-run excede límite de coste, "
            f"superando el umbral configurado: "
            f"{estimated_bytes / 1e9:.2f} GB > {max_bytes_billed / 1e9:.2f} GB."
        )
        logger.warning(msg)
        raise GdeltCostExceededError(msg)

    try:
        # Ejecutar query real
        job_config = bigquery.QueryJobConfig(
            query_parameters=bq_params,
            maximum_bytes_billed=max_bytes_billed,
        )
        df_raw_bq = client.query(_GKG_QUERY, job_config=job_config).to_dataframe()

    except Exception as exc:
        logger.warning(
            "[GDELT][%s] Fallo best-effort (red o límite de BigQuery durante la query real): %s. "
            "Devolviendo DataFrame vacío.",
            market_ticker, exc,
        )
        return pd.DataFrame()

    logger.info(
        "[GDELT][%s] BigQuery devolvió %d filas para %s → %s.",
        market_ticker, len(df_raw_bq), effective_start, effective_end,
    )

    if df_raw_bq.empty:
        return pd.DataFrame()

    # Transformar a records del schema news_sentiment_raw
    records = _bq_rows_to_records(df_raw_bq, market_ticker, sources)

    if not records:
        logger.info(
            "[GDELT][%s] Sin artículos válidos tras parseo.",
            market_ticker,
        )
        return pd.DataFrame()

    # Persistir en BD (si se proporcionó db_url)
    if db_url is not None:
        _upsert_news_raw(records, db_url, schema, table)

    # Agregar por fecha de mercado T+1 (anti-leakage, PIT-02 fix).
    # next_trading_day() avanza al siguiente día bursátil, igual que AV y Finnhub.
    # El +1 calendario previo perdía artículos de viernes/sábado (iban a sáb/dom
    # que no tienen fila en market_features).
    df = pd.DataFrame(records)
    df["market_date"] = pd.to_datetime(
        df["published_at"].dt.date.map(next_trading_day)
    )
    df["weighted_score"] = df["sentiment_score"] * df["relevance_score"]

    agg = df.groupby("market_date").agg(
        news_sentiment_score=("weighted_score", "sum"),
        total_relevance      =("relevance_score", "sum"),
        news_article_count   =("url", "nunique"),
    )
    agg["news_sentiment_score"] = (
        agg["news_sentiment_score"] / agg["total_relevance"].where(
            agg["total_relevance"] > _EPSILON, 1.0
        )
    )
    agg = agg.drop(columns=["total_relevance"])
    agg.index = pd.DatetimeIndex(agg.index)
    agg.index.name = "date"

    logger.info(
        "[GDELT][%s] Agregado: %d días, %d artículos únicos (%.2f GB scaneados)",
        market_ticker, len(agg), df["url"].nunique(), estimated_bytes / 1e9,
    )
    return agg
