"""
data_pipeline/tasks/lm_sentiment.py
=====================================
Features de sentimiento léxico financiero basadas en el diccionario
Loughran-McDonald (LM) 2011.

Motivación académica
--------------------
Los léxicos genéricos (Harvard General Inquirer) malclasifican ~73 % de las
palabras en textos financieros. El léxico LM, construido sobre 10-Ks de la SEC,
es la referencia estándar en NLP financiero cuantitativo.

Ref: Loughran, T., & McDonald, B. (2011). When Is a Liability Not a Liability?
     Textual Analysis, Dictionaries, and 10-Ks.
     The Journal of Finance, 66(1), 35–65.
     https://doi.org/10.1111/j.1540-6261.2010.01625.x

Features producidas
-------------------
  news_lm_pos_ratio  — fracción de palabras positivas LM en las noticias del
                       día anterior. Rango [0, 1].
  news_lm_neg_ratio  — fracción de palabras negativas LM en las noticias del
                       día anterior. Rango [0, 1].
  news_lm_polarity   — (pos - neg) / (pos + neg + ε) ∈ [-1, 1].

Causalidad temporal
-------------------
Una noticia publicada el día natural D se atribuye al siguiente día bursátil
(next_trading_day), no al propio día D. Esto garantiza que ninguna feature de
market_features.date = T usa información disponible después del cierre del
mercado del día T−1.

La implementación usa ``next_trading_day``, que avanza al siguiente día
lunes–viernes (saltando sábado y domingo). Los festivos del NYSE no se
excluyen explícitamente; es una simplificación documentada aceptable para el
TFG (DT-SENT-04).

DT-SENT-03 resuelto (commit 05d05125, 2026-06-01): sentiment.py::fetch_news_sentiment
(AV) y finnhub_news.py usan next_trading_day() al igual que este módulo. Las tres
fuentes y el pipeline LM aplican la misma regla causal. El residual abierto es
DT-SENT-04: next_trading_day() no excluye festivos NYSE (solo salta sábado/domingo).

Columna de texto
----------------
Solo se usa ``title`` porque news_sentiment_raw no tiene columna ``summary``.
El parámetro ``text_columns`` acepta otras columnas si la tabla evoluciona.
"""

from __future__ import annotations

import csv
import logging
import re
from datetime import date, timedelta
from functools import lru_cache
from pathlib import Path
from typing import Dict, List, Optional

import pandas as pd
from prefect import task
from sqlalchemy import create_engine, text

logger = logging.getLogger(__name__)

# ─── Ruta al léxico vendorizado ───────────────────────────────────────────────
_LM_CSV_PATH = (
    Path(__file__).resolve().parents[2]
    / "data_pipeline" / "data" / "lm_dictionary" / "lm_master.csv"
)

# Constante pequeña para evitar división por cero en polarity
_POLARITY_EPS: float = 1e-8


# =============================================================================
# Léxico
# =============================================================================

@lru_cache(maxsize=1)
def load_lm_dictionary() -> Dict[str, set]:
    """Carga el léxico LM una vez por proceso (cacheado con lru_cache).

    Lee ``lm_master.csv`` vendorizado en
    ``data_pipeline/data/lm_dictionary/``. Solo extrae las listas positiva
    y negativa; el resto de categorías (Uncertainty, Litigious, etc.) están
    disponibles en el CSV para extensiones futuras.

    Returns
    -------
    dict[str, set[str]]
        ``{'positive': {palabras...}, 'negative': {palabras...}}``.
        Las palabras están en minúsculas para comparación directa con tokens
        extraídos por ``score_text``.

    Raises
    ------
    FileNotFoundError
        Si ``lm_master.csv`` no está en la ruta esperada.
    """
    if not _LM_CSV_PATH.exists():
        raise FileNotFoundError(
            f"Léxico LM no encontrado en {_LM_CSV_PATH}. "
            "Ejecuta: descarga lm_master.csv desde "
            "https://sraf.nd.edu/loughranmcdonald-master-dictionary/ "
            "y colócalo en data_pipeline/data/lm_dictionary/lm_master.csv"
        )

    positive: set = set()
    negative: set = set()

    with open(_LM_CSV_PATH, newline="", encoding="utf-8") as fh:
        reader = csv.DictReader(fh)
        for row in reader:
            word = row["Word"].lower()
            if int(row.get("Positive", 0) or 0) > 0:
                positive.add(word)
            if int(row.get("Negative", 0) or 0) > 0:
                negative.add(word)

    logger.info(
        "Léxico LM cargado: %d palabras positivas, %d negativas.",
        len(positive), len(negative),
    )
    return {"positive": positive, "negative": negative}


# =============================================================================
# Tokenización y scoring de texto individual
# =============================================================================

_TOKEN_RE = re.compile(r"\b[a-z]+\b")


def score_text(
    text: Optional[str],
    lexicon: Dict[str, set],
) -> Dict[str, int]:
    """Puntúa un texto según el léxico LM.

    Tokenización: minúsculas + ``re.findall(r"\\b[a-z]+\\b")``.
    Solo letras puras (sin dígitos ni guiones). Eficiente y sin dependencias
    externas (no NLTK, no spaCy).

    Parameters
    ----------
    text:
        Texto a analizar. Si es None o vacío, devuelve ceros.
    lexicon:
        Diccionario devuelto por ``load_lm_dictionary()``.

    Returns
    -------
    dict con claves:
        pos_count     — número de tokens positivos LM
        neg_count     — número de tokens negativos LM
        total_tokens  — número total de tokens
    """
    if not text:
        return {"pos_count": 0, "neg_count": 0, "total_tokens": 0}

    tokens = _TOKEN_RE.findall(text.lower())
    pos = lexicon["positive"]
    neg = lexicon["negative"]

    pos_count = sum(1 for t in tokens if t in pos)
    neg_count = sum(1 for t in tokens if t in neg)

    return {
        "pos_count":    pos_count,
        "neg_count":    neg_count,
        "total_tokens": len(tokens),
    }


# =============================================================================
# Causalidad temporal
# =============================================================================

def next_trading_day(d: date) -> date:
    """Devuelve el siguiente día lunes–viernes posterior a ``d``.

    Si ``d`` es lunes–jueves, devuelve ``d + 1 día``.
    Si ``d`` es viernes, devuelve el lunes siguiente.
    Si ``d`` es sábado, devuelve el lunes siguiente.
    Si ``d`` es domingo, devuelve el lunes siguiente.

    Nota: los festivos del NYSE no se excluyen explícitamente (DT-SENT-04).
    Para el TFG esto es una simplificación aceptable y documentada.

    Parameters
    ----------
    d:
        Fecha de publicación de la noticia.

    Returns
    -------
    date
        Día bursátil al que se atribuye la noticia (siguiente lunes–viernes).
    """
    next_day = d + timedelta(days=1)
    while next_day.weekday() >= 5:   # 5=sábado, 6=domingo
        next_day += timedelta(days=1)
    return next_day


def attribute_to_trading_day(published_at: date) -> date:
    """Atribuye la fecha de publicación de una noticia al día bursátil correcto.

    Regla de causalidad: una noticia publicada el día D (cualquier hora) se
    atribuye al siguiente día bursátil next_trading_day(D). Esto garantiza que
    market_features.date = T solo usa información de noticias publicadas antes
    del market open de T.

    Es un wrapper sobre ``next_trading_day`` con nombre descriptivo para que
    la lógica de causalidad sea auditable en una sola línea.

    Parameters
    ----------
    published_at:
        Fecha de publicación (``datetime.date``). Si se pasa un ``datetime``,
        se toma su parte ``.date()``.

    Returns
    -------
    date
        Día bursátil al que contribuye la noticia.
    """
    if hasattr(published_at, "date"):
        published_at = published_at.date()
    return next_trading_day(published_at)


# =============================================================================
# Agregación diaria
# =============================================================================

def aggregate_daily_lm_features(
    news_df: pd.DataFrame,
    lexicon: Dict[str, set],
    text_columns: List[str] = None,
) -> pd.DataFrame:
    """Calcula las tres features LM agregadas por día bursátil.

    Concatena el texto de ``text_columns`` para cada artículo, puntúa con el
    léxico LM y agrega los conteos al día bursátil correspondiente según la
    regla de causalidad (published_at → next_trading_day).

    Política de nulos
    -----------------
    Si para un día bursátil ``total_tokens == 0`` (todos los artículos sin
    texto o texto sin tokens del léxico LM), los tres valores son NaN.
    NaN indica ausencia de señal — es semánticamente distinto de neutralidad
    (0.0). Asignar 0.0 falsearía las medias y sesgaría los modelos.

    Columna de texto
    ----------------
    Por defecto ``text_columns=["title"]`` porque news_sentiment_raw no tiene
    columna ``summary``. Si en el futuro se añade dicha columna, basta con
    pasar ``text_columns=["title", "summary"]``.

    Parameters
    ----------
    news_df:
        DataFrame con al menos las columnas ``published_at`` (datetime o date)
        y las columnas de texto especificadas en ``text_columns``.
    lexicon:
        Resultado de ``load_lm_dictionary()``.
    text_columns:
        Lista de columnas de texto a concatenar. Por defecto ``["title"]``.

    Returns
    -------
    pd.DataFrame
        Columnas: [``date``, ``news_lm_pos_ratio``, ``news_lm_neg_ratio``,
        ``news_lm_polarity``]. Índice ``DatetimeIndex`` con nombre ``"date"``.
        Vacío si ``news_df`` no tiene filas.
    """
    if text_columns is None:
        text_columns = ["title"]

    if news_df.empty:
        return pd.DataFrame(
            columns=["news_lm_pos_ratio", "news_lm_neg_ratio", "news_lm_polarity"]
        )

    df = news_df.copy()

    # Atribuir cada noticia a su día bursátil (causalidad garantizada)
    df["_trading_day"] = df["published_at"].apply(attribute_to_trading_day)

    # Concatenar columnas de texto disponibles (ignorar las ausentes en el DF)
    available_cols = [c for c in text_columns if c in df.columns]
    if not available_cols:
        logger.warning(
            "Ninguna de las columnas de texto %s existe en news_df. "
            "Features LM serán vacías.",
            text_columns,
        )
        return pd.DataFrame(
            columns=["news_lm_pos_ratio", "news_lm_neg_ratio", "news_lm_polarity"]
        )

    df["_text"] = df[available_cols].fillna("").apply(
        lambda row: " ".join(row.values.astype(str)), axis=1
    )

    # Puntuar cada artículo
    scores = df["_text"].apply(lambda t: score_text(t, lexicon))
    df["_pos"]   = scores.apply(lambda s: s["pos_count"])
    df["_neg"]   = scores.apply(lambda s: s["neg_count"])
    df["_total"] = scores.apply(lambda s: s["total_tokens"])

    # Agregar por día bursátil
    agg = df.groupby("_trading_day").agg(
        _pos_sum   =("_pos",   "sum"),
        _neg_sum   =("_neg",   "sum"),
        _total_sum =("_total", "sum"),
    )

    # Calcular ratios y polaridad
    # Si total_sum == 0 (artículos sin tokens del léxico LM): todos NaN.
    # NaN indica ausencia real de señal — es distinto de neutralidad (0.0).
    # Asignar 0.0 sería un relleno falso que sesgaría medias y modelos.
    total = agg["_total_sum"].astype(float)
    pos   = agg["_pos_sum"].astype(float)
    neg   = agg["_neg_sum"].astype(float)

    has_tokens = total > 0
    pos_ratio = pos.where(has_tokens, other=float("nan")) / total.where(has_tokens)
    neg_ratio = neg.where(has_tokens, other=float("nan")) / total.where(has_tokens)
    polarity  = (pos - neg) / (pos + neg + _POLARITY_EPS)
    polarity  = polarity.where(has_tokens, other=float("nan"))  # NaN, no 0.0

    result = pd.DataFrame({
        "news_lm_pos_ratio": pos_ratio,
        "news_lm_neg_ratio": neg_ratio,
        "news_lm_polarity":  polarity,
    }, index=agg.index)

    result.index = pd.DatetimeIndex(result.index)
    result.index.name = "date"

    logger.info(
        "LM sentiment agregado: %d días bursátiles, "
        "pos_ratio media=%.4f, neg_ratio media=%.4f",
        len(result),
        float(result["news_lm_pos_ratio"].mean()) if not result.empty else float("nan"),
        float(result["news_lm_neg_ratio"].mean()) if not result.empty else float("nan"),
    )

    return result


# =============================================================================
# Tarea Prefect: merge en featured_data
# =============================================================================

@task(
    name="merge_lm_sentiment_into_featured",
    retries=1,
    retry_delay_seconds=30,
    description=(
        "Calcula features LM desde news_sentiment_raw y las combina con "
        "featured_data. Best-effort: NULL si no hay noticias o falla la carga."
    ),
)
def merge_lm_sentiment_into_featured(
    featured_data: Dict[str, pd.DataFrame],
    db_url: str,
    table: str = "news_sentiment_raw",
    schema: str = "public",
    text_columns: List[str] = None,
) -> Dict[str, pd.DataFrame]:
    """Lee news_sentiment_raw, computa features LM y hace LEFT JOIN con featured_data.

    La tarea se ejecuta en el paso 7.9c del pipeline diario, después de
    compute_fear_greed_proxy y antes de store_in_db.

    Degradación graceful
    --------------------
    Si la carga del léxico falla (fichero no encontrado), si la BD no tiene
    noticias, o si ocurre cualquier error de procesamiento, las tres columnas
    LM se añaden como NULL sin interrumpir el pipeline.

    Parameters
    ----------
    featured_data:
        Diccionario {ticker: DataFrame} con DatetimeIndex.
    db_url:
        SQLAlchemy connection URL de la BD.
    table:
        Tabla de noticias raw. Por defecto ``"news_sentiment_raw"``.
    schema:
        Schema de la tabla. Por defecto ``"public"``.
    text_columns:
        Columnas de texto a usar. Por defecto ``["title"]``.

    Returns
    -------
    Dict[str, pd.DataFrame]
        El mismo diccionario con las tres columnas LM añadidas en cada ticker.
    """
    import numpy as np
    from data_pipeline.tasks.utils import (
        ALLOWED_SCHEMAS,
        ALLOWED_TABLES,
        validate_sql_identifier,
    )

    if text_columns is None:
        text_columns = ["title"]

    _NULL_COLS = ["news_lm_pos_ratio", "news_lm_neg_ratio", "news_lm_polarity"]

    def _add_null_columns(data: Dict[str, pd.DataFrame]) -> Dict[str, pd.DataFrame]:
        result = dict(data)
        for ticker, df in data.items():
            df_copy = df.copy()
            for col in _NULL_COLS:
                df_copy[col] = np.nan
            result[ticker] = df_copy
        return result

    # 1. Cargar léxico (falla rápido con log, no rompe el pipeline)
    try:
        lexicon = load_lm_dictionary()
    except FileNotFoundError as exc:
        logger.error("LM léxico no encontrado: %s. Features LM serán NULL.", exc)
        return _add_null_columns(featured_data)

    # 2. Determinar rango de fechas necesario
    all_dates: list = []
    for df in featured_data.values():
        if not df.empty:
            try:
                all_dates.extend(df.index.to_list())
            except Exception:
                pass

    if not all_dates:
        return _add_null_columns(featured_data)

    min_date = min(d.date() if hasattr(d, "date") else d for d in all_dates)
    max_date = max(d.date() if hasattr(d, "date") else d for d in all_dates)

    # Las noticias de un día D van al día next_trading_day(D).
    # Para cubrir market_features.date hasta max_date necesitamos noticias
    # publicadas hasta (como mínimo) el día anterior.
    # Ampliamos el rango unos días extra para no perder noticias de fin de semana.
    fetch_from = min_date - timedelta(days=5)
    fetch_to   = max_date

    # 3. Leer noticias desde la BD
    try:
        schema = validate_sql_identifier(schema, ALLOWED_SCHEMAS, "schema")
        table  = validate_sql_identifier(table,  ALLOWED_TABLES,  "table")

        engine = create_engine(db_url, pool_pre_ping=True)
        query  = text(f"""
            SELECT published_at, {', '.join(text_columns)}
            FROM {schema}.{table}
            WHERE published_at::date BETWEEN :from_date AND :to_date
        """)
        with engine.connect() as conn:
            news_df = pd.read_sql(
                query,
                conn,
                params={"from_date": str(fetch_from), "to_date": str(fetch_to)},
            )
        engine.dispose()
    except Exception as exc:
        logger.error(
            "Error al leer %s.%s: %s. Features LM serán NULL.",
            schema, table, exc,
        )
        return _add_null_columns(featured_data)

    if news_df.empty:
        logger.info("Sin noticias en el rango %s–%s. Features LM serán NULL.", fetch_from, fetch_to)
        return _add_null_columns(featured_data)

    # 4. Calcular features LM agregadas por día bursátil
    try:
        lm_daily = aggregate_daily_lm_features(news_df, lexicon, text_columns)
    except Exception as exc:
        logger.error("Error en aggregate_daily_lm_features: %s. Features LM serán NULL.", exc)
        return _add_null_columns(featured_data)

    # 5. Merge en cada ticker (LEFT JOIN — ffill 1 día máximo)
    result = dict(featured_data)
    for ticker, df in featured_data.items():
        if df.empty:
            result[ticker] = df
            continue

        df_copy = df.copy()
        if not isinstance(df_copy.index, pd.DatetimeIndex):
            df_copy.index = pd.DatetimeIndex(df_copy.index)

        if not lm_daily.empty:
            merged = df_copy.join(lm_daily, how="left")
            for col in _NULL_COLS:
                if col in merged.columns:
                    merged[col] = merged[col].ffill(limit=1)
        else:
            merged = df_copy.copy()
            for col in _NULL_COLS:
                merged[col] = np.nan

        result[ticker] = merged
        logger.info(
            "[%s] LM features merged: lm_polarity non-null=%d/%d",
            ticker,
            int(merged["news_lm_polarity"].notna().sum()),
            len(merged),
        )

    return result
