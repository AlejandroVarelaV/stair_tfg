"""
data_pipeline/tasks/constituents.py
=====================================
Tarea Prefect que actualiza public.sp500_constituents con los top holdings
del ETF SPY obtenidos de yfinance.funds_data.top_holdings.

Se llama desde daily_pipeline.py en el paso 3.5 (tras fetch_market_data).
Graceful degradation: si yfinance falla, loguea warning y no interrumpe
el pipeline.
"""
from __future__ import annotations

import logging
from datetime import datetime, timezone

import pandas as pd
import yfinance as yf
from prefect import task
from sqlalchemy import create_engine, text

logger = logging.getLogger(__name__)

UPSERT_SQL = text("""
    INSERT INTO public.sp500_constituents (symbol, name, weight, rank, updated_at)
    VALUES (:symbol, :name, :weight, :rank, :updated_at)
    ON CONFLICT (symbol) DO UPDATE SET
        name       = EXCLUDED.name,
        weight     = EXCLUDED.weight,
        rank       = EXCLUDED.rank,
        updated_at = EXCLUDED.updated_at
""")


@task(name="update_sp500_constituents", retries=2, retry_delay_seconds=60)
def update_sp500_constituents(db_url: str, etf_ticker: str = "SPY") -> int:
    """Descarga los top holdings del ETF y hace upsert en sp500_constituents.

    Parameters
    ----------
    db_url:
        SQLAlchemy connection URL.
    etf_ticker:
        Ticker del ETF (por defecto 'SPY').

    Returns
    -------
    int
        Número de filas upsertadas (0 si falla gracefully).
    """
    try:
        holdings: pd.DataFrame = yf.Ticker(etf_ticker).funds_data.top_holdings
    except Exception as exc:
        logger.warning(
            "[%s] No se pudo obtener top holdings de yfinance: %s. "
            "sp500_constituents no se actualiza en este run.",
            etf_ticker, exc,
        )
        return 0

    if holdings is None or holdings.empty:
        logger.warning("[%s] top_holdings vacío. Sin actualización.", etf_ticker)
        return 0

    now = datetime.now(timezone.utc)
    records = [
        {
            "symbol":     symbol,
            "name":       str(row.get("Name", "")).strip()[:200],
            "weight":     float(row.get("Holding Percent", 0.0)),
            "rank":       rank + 1,
            "updated_at": now,
        }
        for rank, (symbol, row) in enumerate(holdings.iterrows())
    ]

    engine = create_engine(db_url, pool_pre_ping=True)
    try:
        with engine.begin() as conn:
            conn.execute(UPSERT_SQL, records)
        logger.info(
            "[%s] sp500_constituents actualizado: %d holdings upsertados.",
            etf_ticker, len(records),
        )
        return len(records)
    except Exception as exc:
        logger.error(
            "[%s] Error al upsertear sp500_constituents: %s",
            etf_ticker, exc, exc_info=True,
        )
        return 0
    finally:
        engine.dispose()
