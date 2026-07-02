"""
scripts/backfill_lm_sentiment.py
=================================
DEPRECADO — lee todas las filas de news_sentiment_raw de una vez (3.5M+) y
causa OOM en entornos WSL con RAM limitada.

Usar en su lugar: scripts/backfill_lm_batched.py (procesa año a año, ~470k
filas/iteración, sin riesgo de OOM).

--- Script original (se conserva para referencia) ---
Backfill retroactivo de las tres features Loughran-McDonald sobre todas las
filas existentes en market_features que tengan cobertura de noticias.

Uso
---
    source venv/bin/activate
    export $(grep -v '^#' .env | xargs)

    # Backfill completo (default):
    python -m scripts.backfill_lm_sentiment

    # Con URL explícita:
    python -m scripts.backfill_lm_sentiment --db-url "postgresql:///market_data"

    # Probar sin persistir:
    python -m scripts.backfill_lm_sentiment --dry-run

    # Solo un ticker:
    python -m scripts.backfill_lm_sentiment --ticker SPY

Pasos
-----
1. Cargar el léxico LM vendorizado (una sola vez).
2. Leer todas las filas de news_sentiment_raw.
3. Calcular features LM por día bursátil con aggregate_daily_lm_features.
4. Para cada ticker en market_features: UPDATE las tres columnas donde
   date coincida con un día con noticias.
5. Imprimir resumen: filas actualizadas / filas con NULL / cobertura %.

Idempotencia
------------
El script puede ejecutarse múltiples veces con el mismo resultado. Las tres
columnas se actualizan siempre que haya noticias para ese día, y se dejan
NULL donde no hay noticias — igual que si se ejecutara una sola vez.
"""

from __future__ import annotations

import argparse
import logging
import os
import sys
from datetime import date

import pandas as pd
from sqlalchemy import create_engine, text

# Asegurar que el raíz del proyecto esté en el path cuando se ejecuta
# directamente (python -m scripts.backfill_lm_sentiment)
sys.path.insert(0, str(__import__("pathlib").Path(__file__).resolve().parents[1]))

from data_pipeline.tasks.lm_sentiment import (
    aggregate_daily_lm_features,
    load_lm_dictionary,
)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)s %(name)s — %(message)s",
)
logger = logging.getLogger("backfill_lm_sentiment")


def _get_db_url(cli_url: str | None) -> str:
    if cli_url:
        return cli_url
    url = os.environ.get("DATABASE_URL")
    if not url:
        raise EnvironmentError(
            "No se encontró DATABASE_URL. Exporta la variable o usa --db-url."
        )
    return url


def run_backfill(
    db_url: str,
    ticker_filter: str | None = None,
    dry_run: bool = False,
) -> None:
    """Calcula y persiste las features LM para todos los días con noticias.

    Parameters
    ----------
    db_url:
        SQLAlchemy connection URL.
    ticker_filter:
        Si se especifica, actualiza solo ese ticker. Si None, todos los
        tickers presentes en market_features.
    dry_run:
        Si True, calcula sin escribir en BD.
    """
    engine = create_engine(db_url, pool_pre_ping=True)

    # ── 1. Cargar léxico ─────────────────────────────────────────────────────
    logger.info("Cargando léxico Loughran-McDonald...")
    lexicon = load_lm_dictionary()
    logger.info(
        "Léxico cargado: %d positivas, %d negativas.",
        len(lexicon["positive"]),
        len(lexicon["negative"]),
    )

    # ── 2. Leer todas las noticias ───────────────────────────────────────────
    logger.info("Leyendo news_sentiment_raw...")
    with engine.connect() as conn:
        news_df = pd.read_sql(
            text("SELECT published_at, title FROM news_sentiment_raw"),
            conn,
        )

    if news_df.empty:
        logger.warning(
            "news_sentiment_raw está vacía. No hay noticias que procesar."
        )
        engine.dispose()
        return

    logger.info("Noticias leídas: %d artículos.", len(news_df))

    # ── 3. Calcular features LM por día bursátil ─────────────────────────────
    logger.info("Calculando features LM...")
    lm_daily = aggregate_daily_lm_features(news_df, lexicon, text_columns=["title"])

    if lm_daily.empty:
        logger.warning("No se generaron features LM (sin tokens reconocibles).")
        engine.dispose()
        return

    logger.info(
        "Features LM calculadas para %d días bursátiles (rango: %s — %s).",
        len(lm_daily),
        lm_daily.index.min().date(),
        lm_daily.index.max().date(),
    )

    # ── 4. Obtener tickers a actualizar ──────────────────────────────────────
    with engine.connect() as conn:
        tickers_result = conn.execute(
            text("SELECT DISTINCT ticker FROM market_features ORDER BY ticker")
        )
        all_tickers = [row[0] for row in tickers_result]

    if ticker_filter:
        if ticker_filter not in all_tickers:
            logger.error(
                "Ticker '%s' no encontrado en market_features. "
                "Disponibles: %s",
                ticker_filter, all_tickers,
            )
            engine.dispose()
            return
        tickers = [ticker_filter]
    else:
        tickers = all_tickers

    logger.info("Tickers a actualizar: %s", tickers)

    # ── 5. UPDATE por ticker ─────────────────────────────────────────────────
    total_updated = 0
    lm_dates = set(lm_daily.index.date)

    update_sql = text("""
        UPDATE market_features
        SET
            news_lm_pos_ratio = :pos_ratio,
            news_lm_neg_ratio = :neg_ratio,
            news_lm_polarity  = :polarity
        WHERE ticker = :ticker
          AND date   = :mf_date
    """)

    for ticker in tickers:
        ticker_updated = 0

        try:
            # Iterar con barra de progreso si tqdm está disponible
            try:
                from tqdm import tqdm
                iterable = tqdm(lm_daily.iterrows(), total=len(lm_daily), desc=ticker)
            except ImportError:
                iterable = lm_daily.iterrows()

            params_batch = []
            for idx, row in iterable:
                d = idx.date() if hasattr(idx, "date") else idx
                params_batch.append({
                    "pos_ratio": None if pd.isna(row["news_lm_pos_ratio"]) else float(row["news_lm_pos_ratio"]),
                    "neg_ratio": None if pd.isna(row["news_lm_neg_ratio"]) else float(row["news_lm_neg_ratio"]),
                    "polarity":  float(row["news_lm_polarity"]),
                    "ticker":    ticker,
                    "mf_date":   str(d),
                })

            if not dry_run and params_batch:
                with engine.begin() as conn:
                    result = conn.execute(update_sql, params_batch)
                    ticker_updated = result.rowcount
            elif dry_run:
                ticker_updated = len(params_batch)  # simulado

            logger.info(
                "[%s] %d filas actualizadas (dry_run=%s).",
                ticker, ticker_updated, dry_run,
            )
            total_updated += ticker_updated

        except Exception as exc:
            logger.error("[%s] Error durante UPDATE: %s", ticker, exc, exc_info=True)
            continue

    # ── 6. Resumen ────────────────────────────────────────────────────────────
    logger.info("=" * 60)
    logger.info("BACKFILL LM SENTIMENT — RESUMEN")
    logger.info("Días bursátiles con noticias: %d", len(lm_daily))
    logger.info("Tickers procesados:           %d", len(tickers))
    logger.info("Filas actualizadas (total):   %d", total_updated)
    if dry_run:
        logger.info("DRY RUN — no se ha escrito nada en BD")

    if not dry_run:
        # Verificar cobertura resultante
        with engine.connect() as conn:
            coverage = conn.execute(
                text(
                    "SELECT COUNT(*) FROM market_features "
                    "WHERE news_lm_polarity IS NOT NULL"
                )
            ).scalar()
        logger.info(
            "Filas con news_lm_polarity IS NOT NULL: %d", coverage
        )

    engine.dispose()
    logger.info("Backfill completado.")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Backfill retroactivo de features Loughran-McDonald en market_features.",
    )
    parser.add_argument(
        "--db-url",
        default=None,
        help="SQLAlchemy URL (por defecto, usa DATABASE_URL del entorno).",
    )
    parser.add_argument(
        "--ticker",
        default=None,
        help="Actualizar solo este ticker (por defecto todos).",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Calcular sin escribir en BD.",
    )
    args = parser.parse_args()

    db_url = _get_db_url(args.db_url)
    run_backfill(
        db_url=db_url,
        ticker_filter=args.ticker,
        dry_run=args.dry_run,
    )


if __name__ == "__main__":
    main()
