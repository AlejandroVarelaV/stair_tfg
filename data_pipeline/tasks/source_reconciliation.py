"""
data_pipeline/tasks/source_reconciliation.py
================================================
[N8] Comparación reutilizable: lo que hay en market_features vs. lo que
dice la fuente (FRED), para las columnas construidas a partir de series
FRED de baja frecuencia (yield_spread_10y3m, fed_funds_rate).

Por qué existe este módulo
---------------------------
El incidente que motivó N1-N7 tuvo TRES formas distintas de que un dato
malo pasara inadvertido:
  1. NULL por serie mal configurada (TB3MS mensual en vez de DGS3MO diaria).
  2. NULL por una excepción tragada (FEDFUNDS fetch failed (None)).
  3. Un valor NO-NULL que parece bueno pero no lo es (el valor mensual de
     GS10-TB3MS escrito como si fuera diario — ver N7).
Las tres comparten la misma causa raíz: nada comparaba nunca lo que hay en
la BD contra la fuente. Antes de este módulo esa comparación vivía
enterrada, ad-hoc y sin tests, dentro de scripts/repair_fred_history.py
(_build_diff). Aquí se extrae como pieza reutilizable e independiente:

  - N5 (backfill) la usa para decidir qué NULL rellenar y qué valores
    no-NULL reportar (nunca modificar — ver el propio N5).
  - Puede invocarse sola, en cualquier momento, para auditar sin reparar
    nada (ver el bloque `if __name__ == "__main__"` más abajo).
  - NO está conectada a ningún cron todavía — se ejecuta a mano.

Reutiliza, no reimplementa
----------------------------
El "valor esperado" de cada columna se calcula llamando a las MISMAS
funciones de producción que ya lo hacen en el pipeline diario
(fetch_macro_data + compute_yield_spread de ingestion.py, _fetch_fedfunds
de macro_features.py) — nunca una fórmula paralela. Es precisamente tener
dos fórmulas distintas para la misma columna (DGS10-DGS3MO en un sitio,
GS10-TB3MS en otro) lo que causó el problema de N7. La única duplicación
deliberada es el ffill mensual→diario de FEDFUNDS (2 líneas, ver
_expected_fed_funds_rate): traer compute_macro_features completo arrastraría
yfinance y el fetch de TLT/GLD, que esta auditoría no necesita.
"""

from __future__ import annotations

import argparse
import logging
import sys
from dataclasses import asdict, dataclass
from datetime import date, timedelta
from typing import List, Optional
from unittest.mock import patch

import pandas as pd
from sqlalchemy import create_engine, text

import data_pipeline.tasks.ingestion as _ingestion_mod
from data_pipeline.tasks.ingestion import compute_yield_spread, fetch_macro_data
from data_pipeline.tasks.macro_features import _fetch_fedfunds

# fetch_macro_data.fn() se llama fuera de un flow de Prefect (este módulo no
# es un flow) — get_run_logger() exige un contexto de run activo y revienta
# si no lo hay. Mismo patrón que scripts/repair_fred_history.py: un stub que
# devuelve un logger normal de librería.
_audit_log = logging.getLogger("source_reconciliation")


def _stub_get_run_logger():
    return _audit_log

# Columnas auditadas por este módulo. Añadir aquí si en el futuro se
# necesita reconciliar otra columna alimentada por FRED de baja frecuencia.
RECONCILED_COLUMNS: tuple[str, ...] = ("yield_spread_10y3m", "fed_funds_rate")

# Tolerancia por defecto para considerar dos floats "iguales". FRED publica
# estas series con 2 decimales; 0.005 absorbe ruido de redondeo/serialización
# sin dejar pasar una discrepancia real (los mismatches encontrados en N7
# fueron de 0.07 a 0.25 — muy por encima de esta tolerancia).
DEFAULT_TOLERANCE = 0.005

_YIELD_SPREAD_FRED_SERIES = [
    {"id": "DGS10", "name": "rate_10y"},
    {"id": "DGS3MO", "name": "rate_3m"},
]

# Ticker interno usado solo para pasar por la forma que exigen
# fetch_macro_data/compute_yield_spread (Dict[ticker, DataFrame]). No toca
# la BD ni colisiona con ningún ticker real.
_PROBE_TICKER = "__source_reconciliation_probe__"


@dataclass(frozen=True)
class Discrepancy:
    """Una celda (fecha, columna) donde market_features y FRED no coinciden."""

    date: date
    column: str
    db_value: Optional[float]
    source_value: float
    kind: str  # "null_in_db" | "mismatch"


def _load_db_values(engine, ticker: str, start: date, end: date) -> pd.DataFrame:
    cols = ", ".join(RECONCILED_COLUMNS)
    query = text(f"""
        SELECT date, {cols}
        FROM public.market_features
        WHERE ticker = :ticker AND date BETWEEN :start AND :end
        ORDER BY date
    """)
    df = pd.read_sql(query, engine, params={"ticker": ticker, "start": start, "end": end})
    if df.empty:
        return df
    df["date"] = pd.to_datetime(df["date"])
    return df.set_index("date")


def _expected_yield_spread(start: date, dates: pd.DatetimeIndex) -> pd.Series:
    """Valor esperado de yield_spread_10y3m, vía las tasks de producción
    (fetch_macro_data + compute_yield_spread) — DGS10-DGS3MO, nunca GS10-TB3MS."""
    fabricated_last_dates = {_PROBE_TICKER: start - timedelta(days=1)}
    with patch.object(_ingestion_mod, "get_run_logger", _stub_get_run_logger):
        macro_data = fetch_macro_data.fn(
            last_dates=fabricated_last_dates,
            fred_series=_YIELD_SPREAD_FRED_SERIES,
        )
    # compute_yield_spread hace `if df.empty: continue` — un DataFrame con
    # filas pero 0 columnas cuenta como .empty para pandas (shape (n, 0) no
    # tiene elementos), así que necesita al menos una columna dummy para no
    # ser saltado.
    probe_df = pd.DataFrame(index=dates, data={"_probe": 0})
    featured = compute_yield_spread(
        macro_data=macro_data,
        featured_data={_PROBE_TICKER: probe_df},
    )
    result = featured[_PROBE_TICKER]
    if "yield_spread_10y3m" not in result.columns:
        return pd.Series(index=dates, dtype=float)
    return result["yield_spread_10y3m"].reindex(dates)


def _expected_fed_funds_rate(end: date, dates: pd.DatetimeIndex) -> pd.Series:
    """Valor esperado de fed_funds_rate: FEDFUNDS forward-filled a diario,
    mismo criterio que compute_macro_features en macro_features.py."""
    fedfunds_raw = _fetch_fedfunds(date(2000, 1, 1), end)
    if fedfunds_raw is None or fedfunds_raw.empty:
        return pd.Series(index=dates, dtype=float)

    # Duplicado deliberado de compute_macro_features (macro_features.py) —
    # ver docstring del módulo para la justificación.
    full_daily_idx = pd.date_range(fedfunds_raw.index.min(), end, freq="D")
    fedfunds_daily = fedfunds_raw.reindex(full_daily_idx).ffill()
    return fedfunds_daily.reindex(dates)


def find_macro_discrepancies(
    db_url: str,
    ticker: str,
    start: date,
    end: date,
    tolerance: float = DEFAULT_TOLERANCE,
) -> pd.DataFrame:
    """
    Compara market_features contra FRED en [start, end] para `ticker`.

    Devuelve un DataFrame con una fila por celda discrepante:
        date, column, db_value, source_value, kind
    donde kind es:
        "null_in_db" — la BD tiene NULL pero FRED sí tiene un valor
                       (candidata a backfill).
        "mismatch"   — la BD tiene un valor, pero difiere del recalculado
                       desde FRED en más de `tolerance` (candidata a
                       revisión manual — nunca se sobrescribe sola).

    Solo compara fechas que YA EXISTEN en market_features para `ticker`
    (nunca evalúa fechas ausentes) y solo emite un veredicto cuando FRED sí
    tiene un valor esperado para esa fecha — si la propia fuente no tiene
    dato ahí (p.ej. antes de la primera observación disponible), la celda
    se omite en vez de reportarse como discrepancia.

    No modifica nada — es una función de solo lectura.
    """
    if start > end:
        raise ValueError(f"start ({start}) es posterior a end ({end}).")

    engine = create_engine(db_url, pool_pre_ping=True)
    try:
        db_df = _load_db_values(engine, ticker, start, end)
    finally:
        engine.dispose()

    empty_result = pd.DataFrame(
        columns=["date", "column", "db_value", "source_value", "kind"]
    )
    if db_df.empty:
        return empty_result

    dates = db_df.index

    expected = {
        "yield_spread_10y3m": _expected_yield_spread(start, dates),
        "fed_funds_rate": _expected_fed_funds_rate(end, dates),
    }

    rows: List[Discrepancy] = []
    for col in RECONCILED_COLUMNS:
        db_series = db_df[col]
        src_series = expected[col]
        for d in dates:
            db_val = db_series.loc[d]
            src_val = src_series.loc[d] if d in src_series.index else None

            if src_val is None or pd.isna(src_val):
                continue  # sin dato de fuente aquí — no hay veredicto posible

            src_val = float(src_val)
            if pd.isna(db_val):
                rows.append(Discrepancy(d.date(), col, None, src_val, "null_in_db"))
            elif abs(float(db_val) - src_val) > tolerance:
                rows.append(
                    Discrepancy(d.date(), col, float(db_val), src_val, "mismatch")
                )

    if not rows:
        return empty_result
    return pd.DataFrame([asdict(r) for r in rows])


# ─────────────────────────────────────────────────────────────────────────────
# CLI — para auditar a mano. NO conectado a ningún cron (a propósito, ver N8).
# ─────────────────────────────────────────────────────────────────────────────

def _parse_args(argv: Optional[List[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Audita market_features contra FRED para yield_spread_10y3m "
        "y fed_funds_rate. Solo lectura — no modifica nada.",
    )
    parser.add_argument("--db-url", required=True, help="SQLAlchemy connection URL")
    parser.add_argument("--ticker", default="SPY")
    parser.add_argument("--start", required=True, help="Fecha inicio ISO (YYYY-MM-DD)")
    parser.add_argument("--end", default=date.today().isoformat(), help="Fecha fin ISO")
    parser.add_argument("--tolerance", type=float, default=DEFAULT_TOLERANCE)
    return parser.parse_args(argv)


def main(argv: Optional[List[str]] = None) -> int:
    args = _parse_args(argv)
    start = date.fromisoformat(args.start)
    end = date.fromisoformat(args.end)

    print(f"Auditando {args.ticker} en [{start}, {end}] (tolerancia={args.tolerance}) ...")
    diff = find_macro_discrepancies(
        db_url=args.db_url,
        ticker=args.ticker,
        start=start,
        end=end,
        tolerance=args.tolerance,
    )

    if diff.empty:
        print("Sin discrepancias — market_features coincide con FRED en todo el rango.")
        return 0

    for col in RECONCILED_COLUMNS:
        col_diff = diff[diff["column"] == col]
        n_null = int((col_diff["kind"] == "null_in_db").sum())
        n_mismatch = int((col_diff["kind"] == "mismatch").sum())
        print(f"\n[{col}] {n_null} NULL en BD | {n_mismatch} valores que no coinciden con FRED")
        if n_mismatch:
            sample = col_diff[col_diff["kind"] == "mismatch"].head(10)
            for _, row in sample.iterrows():
                print(
                    f"    {row['date']} | BD={row['db_value']:.4f} | "
                    f"FRED={row['source_value']:.4f} | "
                    f"diff={row['db_value'] - row['source_value']:+.4f}"
                )

    print(f"\nTotal de celdas discrepantes: {len(diff)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
