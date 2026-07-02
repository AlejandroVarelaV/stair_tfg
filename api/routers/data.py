"""
api/routers/data.py
====================
Endpoints de acceso a datos de mercado.

ENDPOINTS:
  GET /api/v1/data/prices
  GET /api/v1/data/features
  GET /api/v1/data/sentiment
  GET /api/v1/data/news
"""

from __future__ import annotations

import logging
import os

import httpx
from datetime import date, datetime, timezone
from typing import List, Optional

import pandas as pd
from fastapi import APIRouter, HTTPException, Query
from sqlalchemy import create_engine
from sqlalchemy.engine import Engine

from api.schemas import (
    ConstituentSentiment,
    ConstituentsResponse,
    DailyBriefing,
    FeatureRow,
    FeaturesResponse,
    NewsItem,
    PriceBar,
    PricesResponse,
    SentimentRow,
    SentimentResponse,
    StatisticalTestsResponse,
)
from data_pipeline.tasks.briefing import (
    sentiment_label as _sentiment_label,
    BriefingResult,
    fetch_news_for_briefing,
    build_briefing_from_headlines,
    read_cached_briefing,
    write_briefing_cache,
)

logger = logging.getLogger(__name__)

router = APIRouter(tags=["Data"])

DB_URL = os.getenv("DATABASE_URL", "postgresql://user:pass@localhost:5432/sp500")

_engine: Engine = create_engine(DB_URL, pool_pre_ping=True)


# =========================================================================== #
# GET /prices                                                                   #
# =========================================================================== #


@router.get(
    "/prices",
    response_model=PricesResponse,
    summary="Serie de precios OHLCV",
    description=(
        "Devuelve la serie de precios OHLCV + adj_close + log_return "
        "desde market_features para el activo y rango dados. "
        "Usar para los gráficos de velas del dashboard."
    ),
    responses={
        404: {"description": "No hay datos para los criterios dados."},
        500: {"description": "Error de base de datos."},
    },
)
def get_prices(
    ticker:      str  = Query(default="SPY"),
    start:       date = Query(description="Fecha de inicio (inclusive)."),
    end:         date = Query(description="Fecha de fin (inclusive)."),
    granularity: str  = Query(default="daily", description="daily | weekly | monthly."),
) -> PricesResponse:
    """
    Lee OHLCV desde market_features para el rango de fechas dado.
    Aplica resampleo si granularity != 'daily'.
    """
    if start > end:
        raise HTTPException(status_code=422, detail="start debe ser anterior o igual a end.")

    try:
        query = """
            SELECT date, open, high, low, close, adj_close, volume, log_return
            FROM public.market_features
            WHERE ticker = %(ticker)s
              AND date BETWEEN %(start)s AND %(end)s
              AND data_quality = ANY(%(quality)s)
            ORDER BY date ASC
        """
        df = pd.read_sql(
            query,
            con=_engine,
            params={
                "ticker":  ticker,
                "start":   start.isoformat(),
                "end":     end.isoformat(),
                "quality": ["ok", "warning", "unvalidated"],
            },
            parse_dates=["date"],
        )
    except Exception as exc:
        logger.error("Error al leer precios de DB: %s", exc, exc_info=True)
        raise HTTPException(status_code=500, detail=f"Error de base de datos: {exc}")

    if df.empty:
        raise HTTPException(
            status_code=404,
            detail=f"No hay datos para ticker='{ticker}' entre {start} y {end}.",
        )

    # Resampleo si se solicita — lógica inline para no depender de _resample_dataframe
    # (función privada de ml_contract). Reglas coherentes con ml_contract.RESAMPLE_AGG_RULES.
    if granularity != "daily":
        freq_map = {"weekly": "W-FRI", "monthly": "ME"}
        freq = freq_map.get(granularity, "W-FRI")
        agg = {
            "open": "first", "high": "max", "low": "min",
            "close": "last", "adj_close": "last",
            "volume": "sum", "log_return": "sum",
        }
        df = df.set_index("date")
        df.index = pd.DatetimeIndex(df.index)
        df = df.resample(freq).agg({c: r for c, r in agg.items() if c in df.columns})
        df = df.dropna(how="all").reset_index()

    bars = [
        PriceBar(
            date=row["date"].date() if hasattr(row["date"], "date") else row["date"],
            open=float(row.get("open", 0) or 0),
            high=float(row.get("high", 0) or 0),
            low=float(row.get("low", 0) or 0),
            close=float(row.get("close", 0) or 0),
            adj_close=float(row.get("adj_close", 0) or 0),
            volume=float(row.get("volume", 0) or 0),
            log_return=float(row["log_return"]) if pd.notna(row.get("log_return")) else None,
        )
        for _, row in df.iterrows()
    ]

    return PricesResponse(
        ticker=ticker,
        granularity=granularity,
        start=start,
        end=end,
        n_bars=len(bars),
        bars=bars,
    )


# =========================================================================== #
# GET /features                                                                 #
# =========================================================================== #


@router.get(
    "/features",
    response_model=FeaturesResponse,
    summary="Features ML completas",
    description=(
        "Devuelve las features completas usadas por los modelos ML: "
        "volatilidades (vol_5d…vol_252d), momentums (momentum_5d…momentum_252d) "
        "y yield_spread_10y3m. Usar para el panel de features del dashboard."
    ),
    responses={
        404: {"description": "No hay features para los criterios dados."},
    },
)
def get_features(
    ticker: str  = Query(default="SPY"),
    start:  date = Query(description="Fecha de inicio."),
    end:    date = Query(description="Fecha de fin."),
) -> FeaturesResponse:
    """
    Lee las columnas de features desde market_features para el rango dado.
    """
    if start > end:
        raise HTTPException(status_code=422, detail="start debe ser anterior o igual a end.")

    feature_cols = [
        # ── rolling volatility ────────────────────────────────────────────
        "vol_5d", "vol_10d", "vol_21d", "vol_63d", "vol_126d", "vol_252d",
        # ── rolling momentum ──────────────────────────────────────────────
        "momentum_5d", "momentum_10d", "momentum_21d",
        "momentum_63d", "momentum_126d", "momentum_252d",
        # ── macro spread ──────────────────────────────────────────────────
        "yield_spread_10y3m",
        # ── technical indicators (migration 005) ──────────────────────────
        "mom_1m", "mom_3m", "mom_6m", "mom_12m", "mom_accel",
        "macd_histogram", "rsi_14", "is_bull_regime",
        "dist_sma50", "dist_sma200", "dist_to_rolling_high",
        "rolling_drawdown_3m", "bb_position",
        "vol_zscore", "vol_ratio_6m", "vol_change_21d",
        # ── VIX-derived (migration 006, PARTE A) ──────────────────────────
        "vix_level", "vix_above_20", "vix_above_30",
        "vix_ratio_6m", "vix_change_21d",
        # ── macro-economic (migration 006, PARTE B) ───────────────────────
        "fed_funds_rate", "fed_funds_change_21d", "fed_raising_cycle",
        "tlt_return_21d", "gld_close_norm",
        # ── seasonal / calendar (migration 006, PARTE C) ──────────────────
        "is_january", "is_december", "is_may_to_october",
        "month_of_year", "prev_day_was_down",
    ]
    select_cols = ", ".join(["date"] + feature_cols)

    try:
        query = f"""
            SELECT {select_cols}
            FROM public.market_features
            WHERE ticker = %(ticker)s
              AND date BETWEEN %(start)s AND %(end)s
              AND data_quality = ANY(%(quality)s)
            ORDER BY date ASC
        """
        df = pd.read_sql(
            query,
            con=_engine,
            params={
                "ticker":  ticker,
                "start":   start.isoformat(),
                "end":     end.isoformat(),
                "quality": ["ok", "warning", "unvalidated"],
            },
            parse_dates=["date"],
        )
    except Exception as exc:
        logger.error("Error al leer features de DB: %s", exc, exc_info=True)
        raise HTTPException(status_code=500, detail=f"Error de base de datos: {exc}")

    if df.empty:
        raise HTTPException(
            status_code=404,
            detail=f"No hay features para ticker='{ticker}' entre {start} y {end}.",
        )

    def _safe_float(val):
        try:
            f = float(val)
            return None if pd.isna(f) else f
        except (TypeError, ValueError):
            return None

    rows = [
        FeatureRow(
            date=row["date"].date() if hasattr(row["date"], "date") else row["date"],
            **{col: _safe_float(row.get(col)) for col in feature_cols},
        )
        for _, row in df.iterrows()
    ]

    return FeaturesResponse(
        ticker=ticker,
        start=start,
        end=end,
        n_rows=len(rows),
        features=rows,
    )


# =========================================================================== #
# GET /sentiment                                                                #
# =========================================================================== #


@router.get(
    "/sentiment",
    response_model=SentimentResponse,
    summary="Indicadores de sentimiento de mercado",
    description=(
        "Devuelve vix_close, vix_sentiment y news_sentiment_score "
        "para el rango dado. Usar para el panel de sentimiento del dashboard."
    ),
    responses={
        404: {"description": "No hay datos de sentimiento para los criterios dados."},
    },
)
def get_sentiment(
    ticker: str  = Query(default="SPY"),
    start:  date = Query(description="Fecha de inicio."),
    end:    date = Query(description="Fecha de fin."),
) -> SentimentResponse:
    """
    Lee indicadores de sentimiento desde market_features.

    vix_sentiment se calcula en este endpoint:
      VIX < 15  → 'greed'
      VIX 15-25 → 'neutral'
      VIX > 25  → 'fear'
    """
    if start > end:
        raise HTTPException(status_code=422, detail="start debe ser anterior o igual a end.")

    try:
        query = """
            SELECT date, vix_close, vix_sentiment, news_sentiment_score,
                   epu_normalized, fear_greed_proxy
            FROM public.market_features
            WHERE ticker = %(ticker)s
              AND date BETWEEN %(start)s AND %(end)s
              AND data_quality = ANY(%(quality)s)
            ORDER BY date ASC
        """
        df = pd.read_sql(
            query,
            con=_engine,
            params={
                "ticker":  ticker,
                "start":   start.isoformat(),
                "end":     end.isoformat(),
                "quality": ["ok", "warning", "unvalidated"],
            },
            parse_dates=["date"],
        )
    except Exception as exc:
        logger.error("Error al leer sentimiento de DB: %s", exc, exc_info=True)
        raise HTTPException(status_code=500, detail=f"Error de base de datos: {exc}")

    if df.empty:
        raise HTTPException(
            status_code=404,
            detail=f"No hay datos de sentimiento para ticker='{ticker}' entre {start} y {end}.",
        )

    def _vix_label(vix: float | None) -> str | None:
        if vix is None or pd.isna(vix):
            return None
        if vix < 15:
            return "greed"
        if vix <= 25:
            return "neutral"
        return "fear"

    series = [
        SentimentRow(
            date=row["date"].date() if hasattr(row["date"], "date") else row["date"],
            vix_close=float(row["vix_close"]) if pd.notna(row.get("vix_close")) else None,
            vix_sentiment=_vix_label(row.get("vix_close")),
            vix_sentiment_score=(
                float(row["vix_sentiment"])
                if pd.notna(row.get("vix_sentiment"))
                else None
            ),
            news_sentiment_score=(
                float(row["news_sentiment_score"])
                if pd.notna(row.get("news_sentiment_score"))
                else None
            ),
            epu_normalized=(
                float(row["epu_normalized"])
                if pd.notna(row.get("epu_normalized"))
                else None
            ),
            fear_greed_proxy=(
                float(row["fear_greed_proxy"])
                if pd.notna(row.get("fear_greed_proxy"))
                else None
            ),
        )
        for _, row in df.iterrows()
    ]

    return SentimentResponse(
        ticker=ticker,
        start=start,
        end=end,
        n_rows=len(series),
        series=series,
    )


# =========================================================================== #
# GET /constituents                                                             #
# =========================================================================== #

def _constituent_label(score: Optional[float]) -> str:
    if score is None:
        return "none"
    if score > 0.10:
        return "positive"
    if score < -0.10:
        return "negative"
    return "neutral"


@router.get(
    "/constituents",
    response_model=ConstituentsResponse,
    summary="Top holdings del ETF con semáforo de sentimiento",
    description=(
        "Devuelve los top N componentes del ETF por peso, enriquecidos con "
        "el score de sentimiento de noticias de los últimos 7 días. "
        "El semáforo: positive >0.10, negative <-0.10, neutral en otro caso, "
        "none si no hay noticias recientes."
    ),
    responses={
        404: {"description": "No hay holdings en sp500_constituents para este ticker."},
    },
)
def get_constituents(
    ticker: str = Query(default="SPY", description="Ticker del ETF."),
    top_n:  int = Query(default=10, ge=1, le=100, description="Número de empresas a devolver."),
) -> ConstituentsResponse:
    """
    Cruza sp500_constituents con news_sentiment_raw (últimos 7 días)
    para calcular el impacto de noticias recientes en cada componente.
    Score = media ponderada de sentiment_score × relevance_score.
    """
    try:
        query = """
            SELECT
                c.rank,
                c.symbol,
                c.name,
                c.weight,
                c.updated_at,
                COUNT(n.id)                                          AS n_articles,
                SUM(n.sentiment_score * n.relevance_score)
                    / NULLIF(SUM(n.relevance_score), 0)              AS sentiment_score,
                MAX(n.published_at)                                  AS last_article_at
            FROM public.sp500_constituents c
            LEFT JOIN public.news_sentiment_raw n
                ON  n.ticker_mentioned = c.symbol
                AND n.published_at    >= NOW() - INTERVAL '7 days'
            GROUP BY c.rank, c.symbol, c.name, c.weight, c.updated_at
            ORDER BY c.rank ASC
            LIMIT %(top_n)s
        """
        df = pd.read_sql(
            query,
            con=_engine,
            params={"top_n": top_n},
        )
    except Exception as exc:
        logger.error("Error al leer constituents de DB: %s", exc, exc_info=True)
        raise HTTPException(status_code=500, detail=f"Error de base de datos: {exc}")

    if df.empty:
        raise HTTPException(
            status_code=404,
            detail=f"No hay holdings en sp500_constituents. Ejecuta el pipeline primero.",
        )

    updated_at = None
    if not df["updated_at"].isna().all():
        ts = df["updated_at"].dropna().iloc[0]
        updated_at = ts.isoformat() if hasattr(ts, "isoformat") else str(ts)

    constituents = [
        ConstituentSentiment(
            rank=int(row["rank"]),
            symbol=str(row["symbol"]),
            name=str(row["name"]),
            weight=float(row["weight"]),
            sentiment_score=(
                float(row["sentiment_score"])
                if pd.notna(row.get("sentiment_score"))
                else None
            ),
            sentiment_label=_constituent_label(
                float(row["sentiment_score"])
                if pd.notna(row.get("sentiment_score"))
                else None
            ),
            n_articles=int(row["n_articles"]) if pd.notna(row.get("n_articles")) else 0,
            last_article_at=(
                row["last_article_at"].isoformat()
                if pd.notna(row.get("last_article_at")) and hasattr(row["last_article_at"], "isoformat")
                else None
            ),
        )
        for _, row in df.iterrows()
    ]

    return ConstituentsResponse(
        ticker=ticker,
        top_n=top_n,
        updated_at=updated_at,
        constituents=constituents,
    )


# =========================================================================== #
# GET /stats                                                                    #
# =========================================================================== #

_ALLOWED_STAT_COLUMNS = {
    "log_return", "daily_return", "vol_21d", "vol_63d",
    "vol_252d", "momentum_21d", "momentum_63d",
    "vix_close", "vix_sentiment",
}


@router.get(
    "/stats",
    response_model=StatisticalTestsResponse,
    summary="Tests estadísticos sobre una serie temporal",
    description=(
        "Calcula ADF, KPSS, Jarque-Bera, detección de outliers y estadísticos "
        "descriptivos sobre cualquier columna numérica de market_features. "
        "Útil para validar la calidad estadística de los datos (Objetivo O2)."
    ),
    responses={
        404: {"description": "No hay datos para los criterios dados."},
        422: {"description": "Columna no permitida o parámetros inválidos."},
        500: {"description": "Error de base de datos o de cómputo estadístico."},
    },
)
def get_data_stats(
    ticker: str            = Query(default="SPY"),
    column: str            = Query(default="log_return"),
    start:  Optional[str]  = Query(default=None, description="Fecha inicio ISO (opcional)."),
    end:    Optional[str]  = Query(default=None, description="Fecha fin ISO (opcional)."),
) -> StatisticalTestsResponse:
    """
    Devuelve tests estadísticos sobre *column* de market_features para *ticker*.

    Columnas permitidas: log_return, daily_return, vol_21d, vol_63d, vol_252d,
    momentum_21d, momentum_63d, vix_close, vix_sentiment.
    """
    if column not in _ALLOWED_STAT_COLUMNS:
        raise HTTPException(
            status_code=422,
            detail=(
                f"Columna '{column}' no permitida. "
                f"Opciones: {sorted(_ALLOWED_STAT_COLUMNS)}"
            ),
        )

    date_filter = ""
    params: dict = {"ticker": ticker, "column": column}
    if start:
        date_filter += " AND date >= %(start)s"
        params["start"] = start
    if end:
        date_filter += " AND date <= %(end)s"
        params["end"] = end

    # Usar interpolación segura solo para el nombre de columna validado
    query = f"""
        SELECT date, {column}
        FROM public.market_features
        WHERE ticker = %(ticker)s
          AND {column} IS NOT NULL
          {date_filter}
        ORDER BY date ASC
    """  # column está validado contra _ALLOWED_STAT_COLUMNS — no hay inyección SQL

    try:
        df = pd.read_sql(query, con=_engine, params=params, parse_dates=["date"])
    except Exception as exc:
        logger.error("Error al leer columna '%s' de DB: %s", column, exc, exc_info=True)
        raise HTTPException(status_code=500, detail=f"Error de base de datos: {exc}")

    if df.empty:
        raise HTTPException(
            status_code=404,
            detail=(
                f"No hay datos para ticker='{ticker}', column='{column}'"
                + (f", start={start}" if start else "")
                + (f", end={end}" if end else "")
                + "."
            ),
        )

    series = df.set_index("date")[column]

    try:
        from data_pipeline.tasks.validation import compute_statistical_tests
        result = compute_statistical_tests(series, series_name=column)
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc))
    except Exception as exc:
        logger.error("Error en tests estadísticos: %s", exc, exc_info=True)
        raise HTTPException(status_code=500, detail=f"Error en cómputo estadístico: {exc}")

    return StatisticalTestsResponse(
        ticker=ticker,
        column=column,
        start=start,
        end=end,
        **result,
    )


# =========================================================================== #
# GET /news                                                                     #
# =========================================================================== #



@router.get(
    "/news",
    response_model=List[NewsItem],
    summary="Noticias recientes con sentimiento",
    description=(
        "Devuelve los últimos artículos de noticias financieras con score de "
        "sentimiento para el ticker dado. Los artículos se deduplicaban por URL "
        "y se ordenan por fecha de publicación descendente."
    ),
    responses={
        404: {"description": "No hay noticias para el ticker dado."},
        500: {"description": "Error de base de datos."},
    },
)
def get_news(
    ticker: str = Query(default="SPY", description="Ticker de mercado."),
    limit:  int = Query(default=8, ge=1, le=50, description="Número máximo de artículos."),
) -> List[NewsItem]:
    """
    Lee noticias desde news_sentiment_raw, deduplica por URL y ordena por fecha.
    El score de sentimiento es del ticker_mentioned con mayor relevance_score.
    """
    try:
        # Usa idx_nsr_market_ticker_date para escanear solo una ventana reciente
        # antes de deduplicar por url — evita el scan de 3,5M filas.
        window = max(200, limit * 20)
        query = """
            WITH recent AS (
                SELECT id, market_ticker, published_at, title, url,
                       sentiment_score, relevance_score, source
                FROM public.news_sentiment_raw
                WHERE market_ticker = %(ticker)s
                ORDER BY published_at DESC
                LIMIT %(window)s
            ),
            deduped AS (
                SELECT DISTINCT ON (url)
                    id, market_ticker, published_at, title, url,
                    sentiment_score, source
                FROM recent
                ORDER BY url, relevance_score DESC, published_at DESC
            )
            SELECT id::text, market_ticker, published_at, title, url,
                   sentiment_score, source
            FROM deduped
            ORDER BY published_at DESC
            LIMIT %(limit)s
        """
        df = pd.read_sql(
            query,
            con=_engine,
            params={"ticker": ticker, "limit": limit, "window": window},
            parse_dates=["published_at"],
        )
    except Exception as exc:
        logger.error("Error al leer noticias de DB: %s", exc, exc_info=True)
        raise HTTPException(status_code=500, detail=f"Error de base de datos: {exc}")

    if df.empty:
        raise HTTPException(
            status_code=404,
            detail=f"No hay noticias para ticker='{ticker}'.",
        )

    return [
        NewsItem(
            id=str(row["id"]),
            ticker=str(row["market_ticker"]),
            headline=str(row["title"]),
            source=str(row["source"]),
            url=str(row["url"]),
            published_at=row["published_at"].isoformat() if hasattr(row["published_at"], "isoformat") else str(row["published_at"]),
            sentiment_score=float(row["sentiment_score"]),
            sentiment_label=_sentiment_label(float(row["sentiment_score"])),
        )
        for _, row in df.iterrows()
    ]


# =========================================================================== #
# GET /briefing                                                                 #
# =========================================================================== #


@router.get(
    "/briefing",
    response_model=DailyBriefing,
    summary="Briefing diario generado por LLM",
    description=(
        "Genera un resumen de mercado en español usando los últimos titulares "
        "de noticias y el modelo Groq llama-3.3-70b-versatile."
    ),
    responses={
        404: {"description": "No hay noticias para el ticker dado."},
        503: {"description": "Groq API no disponible."},
        500: {"description": "Error interno."},
    },
)
def get_briefing(
    ticker: str = Query(default="SPY", description="Ticker de mercado."),
    locale: str = Query(default="es", description="Código de idioma (es | en | gl)."),
) -> DailyBriefing:
    today = datetime.now(timezone.utc).date()
    today_str = today.isoformat()

    # ── 1. Consulta caché (daily_briefing) ───────────────────────────────────
    try:
        cached = read_cached_briefing(_engine, today_str, ticker, locale)
    except Exception as exc:
        logger.error("Error al leer caché de briefing: %s", exc, exc_info=True)
        raise HTTPException(status_code=500, detail=f"Error de base de datos: {exc}")

    if cached is not None:
        logger.info("Briefing servido de caché: ticker=%s locale=%s date=%s", ticker, locale, today)
        return DailyBriefing(
            ticker=ticker,
            generated_at=cached.generated_at,
            sentiment_summary=cached.sentiment_summary,
            text=cached.content,
            highlights=cached.highlights,
        )

    # ── 2. Caché miss: leer noticias y llamar a Groq ─────────────────────────
    try:
        headlines, avg_score = fetch_news_for_briefing(_engine, ticker)
    except LookupError as exc:
        raise HTTPException(status_code=404, detail=str(exc))
    except Exception as exc:
        logger.error("Error al leer noticias para briefing: %s", exc, exc_info=True)
        raise HTTPException(status_code=500, detail=f"Error de base de datos: {exc}")

    if not os.getenv("GROQ_API_KEY", "").strip():
        raise HTTPException(status_code=503, detail="GROQ_API_KEY no configurada.")

    try:
        result = build_briefing_from_headlines(ticker, headlines, avg_score, locale)
    except httpx.HTTPStatusError as exc:
        logger.error("Groq HTTP error: %s", exc)
        raise HTTPException(status_code=503, detail="Groq API no disponible.")
    except Exception as exc:
        logger.error("Error generando briefing: %s", exc, exc_info=True)
        raise HTTPException(status_code=500, detail=f"Error generando briefing: {exc}")

    # ── 3. Guardar en caché para el resto del día ─────────────────────────────
    try:
        write_briefing_cache(_engine, today_str, ticker, locale, result)
        logger.info("Briefing guardado en caché: ticker=%s locale=%s date=%s", ticker, locale, today)
    except Exception as exc:
        logger.warning("No se pudo guardar briefing en caché: %s", exc)

    return DailyBriefing(
        ticker=ticker,
        generated_at=result.generated_at,
        sentiment_summary=result.sentiment_summary,
        text=result.content,
        highlights=result.highlights,
    )
