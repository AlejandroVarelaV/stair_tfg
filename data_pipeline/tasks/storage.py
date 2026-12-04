"""
data_pipeline/tasks/storage.py
================================
Task de persistencia: escribe el dict de DataFrames de features en la BD.

El orden de ``all_cols`` define el orden de las columnas en el INSERT/UPSERT.
Las columnas ausentes en un DataFrame concreto se rellenan con None
(→ NULL en BD) por ``_prepare_output_df`` antes de la escritura.
"""

from __future__ import annotations

import logging
from datetime import date, datetime, timezone
from typing import Dict, List, Optional

import pandas as pd
from prefect import task
from sqlalchemy import create_engine, text

logger = logging.getLogger(__name__)

# Columnas de volatilidad y momentum (sufijos generados dinámicamente).
# Se añaden al final de all_cols para no romper la ordenación base.
# Prefijo "vol_" coincide con features.py y el schema de la BD (models.sql).
_VOL_WINDOWS  = [5, 10, 21, 63, 126, 252]
_MOM_WINDOWS  = [5, 10, 21, 63, 126, 252]

vol_cols: List[str] = [f"vol_{w}d"      for w in _VOL_WINDOWS]
mom_cols: List[str] = [f"momentum_{w}d" for w in _MOM_WINDOWS]

# Indicadores técnicos adicionales: momentum con nombres de calendario,
# señales de tendencia (MACD, RSI, SMAs, Bollinger) y régimen de volatilidad.
tech_cols: List[str] = [
    "mom_1m", "mom_3m", "mom_6m", "mom_12m", "mom_accel",
    "macd_histogram", "rsi_14", "is_bull_regime",
    "dist_sma50", "dist_sma200", "dist_to_rolling_high",
    "rolling_drawdown_3m", "bb_position",
    "vol_zscore", "vol_ratio_6m", "vol_change_21d",
]

# Señales VIX derivadas (PARTE A). Requieren vix_close de sentiment pipeline.
vix_feature_cols: List[str] = [
    "vix_level", "vix_above_20", "vix_above_30",
    "vix_ratio_6m", "vix_change_21d",
]

# Features macro-económicos externos (PARTE B). FEDFUNDS, TLT, GLD.
macro_cols: List[str] = [
    "fed_funds_rate", "fed_funds_change_21d", "fed_raising_cycle",
    "tlt_return_21d", "gld_close_norm",
]

# [N3] Columnas alimentadas por fuentes externas best-effort (FRED) donde un
# fallo transitorio de fetch escribe None en el DataFrame del día. Sin
# protección, el UPSERT normal (col = EXCLUDED.col) BORRA en la BD un valor
# bueno de un día anterior con ese None. Para estas columnas el UPSERT usa
# COALESCE(EXCLUDED.col, <tabla>.col): si el valor nuevo es NULL, conserva el
# valor ya existente; si es un valor real (fetch exitoso), lo sobrescribe con
# normalidad. No aplica al resto de columnas (calculadas localmente desde
# precio, donde un None sí es la respuesta correcta y debe escribirse).
_preserve_on_null_cols: frozenset[str] = frozenset({
    "yield_spread_10y3m",
    "fed_funds_rate", "fed_funds_change_21d", "fed_raising_cycle",
})

# Features estacionales / de calendario (PARTE C). Calculados desde el índice de fecha.
seasonal_cols: List[str] = [
    "is_january", "is_december", "is_may_to_october",
    "month_of_year", "prev_day_was_down",
]

# Features de sentimiento macro avanzados (migración 014).
# epu_normalized   : z-score histórico del EPU mensual (Baker, Bloom & Davis, 2016).
# fear_greed_proxy : proxy propio [0,1] de miedo/codicia (NO el índice CNN).
advanced_sentiment_cols: List[str] = [
    "epu_normalized",
    "fear_greed_proxy",
]

# Features de sentimiento léxico Loughran-McDonald (migración 017).
# news_lm_pos_ratio : fracción de palabras positivas LM en noticias del día anterior.
# news_lm_neg_ratio : fracción de palabras negativas LM en noticias del día anterior.
# news_lm_polarity  : (pos - neg) / (pos + neg + ε) ∈ [-1, 1].
lm_sentiment_cols: List[str] = [
    "news_lm_pos_ratio",
    "news_lm_neg_ratio",
    "news_lm_polarity",
]

# ── Orden canónico de columnas en market_features ─────────────────────────
# Las 4 columnas de sentimiento (vix_close, vix_sentiment,
# news_sentiment_score, news_article_count) se incluyen aquí para que
# _prepare_output_df las rellene con NULL cuando el módulo de sentimiento
# está desactivado o no tiene datos para ese día.
all_cols: List[str] = (
    [
        "ticker", "date",
        "open", "high", "low", "close", "adj_close", "volume",
        "dividend_amount", "split_coefficient",
        "yield_spread_10y3m", "daily_return", "log_return",
        # ── target de clasificación (solo como target, nunca feature) ─
        "target_direction",
        # ── señales de sentimiento ──────────────────────────────────
        "vix_close", "vix_sentiment",
        "news_sentiment_score", "news_article_count",
        # ────────────────────────────────────────────────────────────
    ]
    + vol_cols
    + mom_cols
    + tech_cols
    + vix_feature_cols
    + macro_cols
    + seasonal_cols
    + advanced_sentiment_cols
    + lm_sentiment_cols
)


def _prepare_output_df(df: pd.DataFrame, ticker: str) -> pd.DataFrame:
    """Alinea el DataFrame del ticker con ``all_cols``.

    Añade las columnas ausentes (rellenas con ``None``) y descarta las
    columnas no listadas en ``all_cols``. Garantiza que el INSERT/UPSERT
    recibe siempre el mismo número y orden de columnas, independientemente
    de si el módulo de sentimiento está activo.

    Parameters
    ----------
    df:
        DataFrame de features para un ticker concreto.
    ticker:
        Nombre del ticker (p. ej. ``"SPY"``). Se inserta como columna
        si no está ya presente.

    Returns
    -------
    pd.DataFrame
        DataFrame con exactamente las columnas de ``all_cols``, en ese orden.
    """
    out = df.copy()
    out["ticker"] = ticker

    for col in all_cols:
        if col not in out.columns:
            out[col] = None

    return out[all_cols]


@task(name="store_in_db", retries=2, retry_delay_seconds=30)
def store_in_db(
    featured_data: Dict[str, pd.DataFrame],
    db_url: str,
    table: str = "market_features",
    schema: str = "public",
) -> None:
    """Persiste el dict de features en ``{schema}.{table}`` vía UPSERT.

    Parameters
    ----------
    featured_data:
        Diccionario ``{ticker: DataFrame}`` producido por el pipeline.
    db_url:
        SQLAlchemy connection URL.
    table:
        Tabla de destino. Por defecto ``"market_features"``.
    schema:
        Schema de la tabla. Por defecto ``"public"``.
    """
    engine = create_engine(db_url, pool_pre_ping=True)

    try:
        for ticker, df in featured_data.items():
            if df.empty:
                logger.info("[%s] DataFrame vacío — nada que persistir.", ticker)
                continue

            out_df = _prepare_output_df(df.reset_index(), ticker)
            records = out_df.where(pd.notnull(out_df), None).to_dict("records")

            cols_sql   = ", ".join(all_cols)
            params_sql = ", ".join(f":{c}" for c in all_cols)
            # UPSERT por (ticker, date).
            # [N3] Para _preserve_on_null_cols, COALESCE(EXCLUDED.col, tabla.col)
            # conserva el valor ya persistido cuando el fetch de hoy vino NULL,
            # en vez de borrarlo — ver comentario junto a _preserve_on_null_cols.
            update_sql = ", ".join(
                f"{c} = COALESCE(EXCLUDED.{c}, {schema}.{table}.{c})"
                if c in _preserve_on_null_cols
                else f"{c} = EXCLUDED.{c}"
                for c in all_cols
                if c not in ("ticker", "date")
            )

            upsert = text(f"""
                INSERT INTO {schema}.{table} ({cols_sql})
                VALUES ({params_sql})
                ON CONFLICT (ticker, date) DO UPDATE SET
                    {update_sql}
            """)

            with engine.begin() as conn:
                conn.execute(upsert, records)

            logger.info("[%s] %d filas persistidas en %s.%s.", ticker, len(records), schema, table)
    finally:
        engine.dispose()


@task(name="log_pipeline_run", retries=1, retry_delay_seconds=10)
def log_pipeline_run(
    db_url: str,
    ticker: str,
    records_upserted: int,
    last_date_before: Optional[date] = None,
    flow_run_id: Optional[str] = None,
    status: str = "success",
    error_message: Optional[str] = None,
) -> None:
    """Inserta una fila en ``pipeline_runs`` para auditoría e idempotencia."""
    engine = create_engine(db_url, pool_pre_ping=True)
    try:
        with engine.begin() as conn:
            conn.execute(
                text("""
                    INSERT INTO pipeline_runs
                        (flow_run_id, ticker, last_date_before,
                         records_upserted, status, completed_at, error_message)
                    VALUES
                        (:flow_run_id, :ticker, :last_date_before,
                         :records_upserted, :status, :completed_at, :error_message)
                """),
                {
                    "flow_run_id":      flow_run_id,
                    "ticker":           ticker,
                    "last_date_before": last_date_before,
                    "records_upserted": records_upserted,
                    "status":           status,
                    "completed_at":     datetime.now(tz=timezone.utc),
                    "error_message":    error_message,
                },
            )
        logger.info("[%s] Pipeline run registrado (status=%s, upserted=%d).", ticker, status, records_upserted)
    finally:
        engine.dispose()
