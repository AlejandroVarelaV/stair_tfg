"""
scripts/backfill_macro_nulls.py
==================================
[N5] Backfill idempotente de los NULL en yield_spread_10y3m y fed_funds_rate
ya escritos en market_features — consecuencia del bug de N1/N2 (TB3MS
mensual mal configurado en vez de DGS3MO diaria, ventana de fetch de FRED
demasiado estrecha para series de baja frecuencia).

Reglas de diseño (no solo documentadas — impuestas por el código):
  - Usa find_macro_discrepancies (data_pipeline/tasks/source_reconciliation.py,
    N8) como ÚNICA fuente de verdad sobre qué difiere entre la BD y FRED.
    No reimplementa la comparación ni la fórmula (DGS10-DGS3MO / FEDFUNDS
    forward-filled) — reutilizar esa pieza es precisamente lo que evita
    repetir el error de N7 (dos definiciones distintas para la misma
    columna).
  - Solo escribe celdas con kind == "null_in_db". Las celdas kind ==
    "mismatch" (valor NO-NULL que no coincide con FRED) se REPORTAN, nunca
    se tocan: corregirlas cambiaría datos históricos ya usados para
    entrenar los modelos actuales — esa decisión es del operador, no de
    este script.
  - fed_funds_rate: forward-fill del último valor PUBLICADO en esa fecha
    (sin lookahead) — es exactamente lo que
    source_reconciliation._expected_fed_funds_rate ya calcula.
  - UPDATE, nunca UPSERT: no inserta filas nuevas. Un UPSERT con solo estas
    2 columnas dispararía NOT NULL en columnas ausentes de la fila
    candidata (adj_close, etc.) — mismo motivo documentado en
    repair_fred_history.py.
  - El UPDATE reconfirma `columna IS NULL` en el WHERE (no solo se fía del
    diff leído momentos antes): si algo rellenó esa celda entre la lectura
    y la escritura, esta ejecución no la toca. Por eso es idempotente — una
    segunda pasada no encuentra nada que rellenar.
  - --dry-run: calcula y muestra el plan completo sin escribir nada.
  - --fix-mismatches: opt-in, apagado por defecto. Cuando se pasa, además
    del backfill de NULL habitual, sobrescribe los mismatches de
    yield_spread_10y3m con el valor recalculado desde FRED (misma fuente
    de verdad, find_macro_discrepancies). ALCANCE ESTRICTO: nunca toca
    fed_funds_rate ni ninguna otra columna — sus mismatches (~20 celdas de
    mayo con desvío constante +0.01, posible revisión posterior de FRED)
    se investigan aparte y siguen siendo solo-informe. Sin esta bandera el
    comportamiento no cambia: los mismatches solo se reportan.

Uso (simulación, no escribe nada):
    python -m scripts.backfill_macro_nulls \\
        --db-url "postgresql:///market_data" --ticker SPY \\
        --start 2026-01-01 --end 2026-08-24 --dry-run

Uso (escribe de verdad):
    python -m scripts.backfill_macro_nulls \\
        --db-url "postgresql:///market_data" --ticker SPY \\
        --start 2026-01-01 --end 2026-08-24

Salida (exit code):
    0 = completado (con o sin --dry-run), incluyendo el caso "nada que hacer".
    2 = argumentos inválidos (--start posterior a --end).
"""

from __future__ import annotations

import argparse
import sys
from datetime import date
from typing import List, Optional

import pandas as pd
from sqlalchemy import create_engine, text

from data_pipeline.tasks.source_reconciliation import (
    DEFAULT_TOLERANCE,
    RECONCILED_COLUMNS,
    find_macro_discrepancies,
)

# Única columna que --fix-mismatches puede tocar. Ver "ALCANCE ESTRICTO" en
# el docstring del módulo: fed_funds_rate y cualquier otra columna quedan
# fuera aunque aparezcan como mismatch en el diff.
FIX_MISMATCHES_COLUMN = "yield_spread_10y3m"


def _parse_args(argv: Optional[List[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--db-url", required=True, help="SQLAlchemy connection URL")
    parser.add_argument("--ticker", default="SPY")
    parser.add_argument("--start", required=True, help="Fecha inicio ISO (YYYY-MM-DD)")
    parser.add_argument("--end", default=date.today().isoformat(), help="Fecha fin ISO")
    parser.add_argument("--tolerance", type=float, default=DEFAULT_TOLERANCE)
    parser.add_argument(
        "--dry-run", action="store_true",
        help="Calcula y muestra el plan; no escribe nada en la BD.",
    )
    parser.add_argument(
        "--fix-mismatches", action="store_true",
        help=(
            f"Además del backfill de NULL, sobrescribe los mismatches de "
            f"{FIX_MISMATCHES_COLUMN} con el valor recalculado desde FRED. "
            f"Nunca toca fed_funds_rate ni ninguna otra columna."
        ),
    )
    return parser.parse_args(argv)


def _apply_backfill(engine, ticker: str, to_fill: pd.DataFrame) -> int:
    """UPDATE restringido a (ticker, date, una columna). Nunca inserta filas
    nuevas ni toca ninguna columna fuera de la celda objetivo. Reconfirma
    `columna IS NULL` en el WHERE — solo escribe si sigue siendo NULL en el
    momento del UPDATE."""
    total = 0
    with engine.begin() as conn:
        for col in RECONCILED_COLUMNS:
            rows = to_fill[to_fill["column"] == col]
            if rows.empty:
                continue
            stmt = text(f"""
                UPDATE public.market_features
                SET {col} = :value
                WHERE ticker = :ticker AND date = :date AND {col} IS NULL
            """)
            for _, row in rows.iterrows():
                result = conn.execute(
                    stmt,
                    {"value": row["source_value"], "ticker": ticker, "date": row["date"]},
                )
                total += result.rowcount
    return total


def _apply_mismatch_fix(engine, ticker: str, rows: pd.DataFrame) -> int:
    """UPDATE restringido a (ticker, date, FIX_MISMATCHES_COLUMN). Solo se
    invoca con --fix-mismatches y solo con filas kind == "mismatch" de
    FIX_MISMATCHES_COLUMN (yield_spread_10y3m) — nunca fed_funds_rate ni
    ninguna otra columna, sin importar qué contenga `rows`."""
    if rows.empty:
        return 0
    total = 0
    stmt = text(f"""
        UPDATE public.market_features
        SET {FIX_MISMATCHES_COLUMN} = :value
        WHERE ticker = :ticker AND date = :date AND {FIX_MISMATCHES_COLUMN} IS NOT NULL
    """)
    with engine.begin() as conn:
        for _, row in rows.iterrows():
            result = conn.execute(
                stmt,
                {"value": row["source_value"], "ticker": ticker, "date": row["date"]},
            )
            total += result.rowcount
    return total


def _print_section(title: str, rows: pd.DataFrame, show_values: bool) -> None:
    print("\n" + "=" * 70)
    print(title)
    print("=" * 70)
    if rows.empty:
        print("  Ninguno.")
        return
    for col in RECONCILED_COLUMNS:
        col_rows = rows[rows["column"] == col]
        if col_rows.empty:
            continue
        print(
            f"  [{col}] {len(col_rows)} filas | "
            f"{col_rows['date'].min()} -> {col_rows['date'].max()}"
        )
        if show_values:
            sample = col_rows.head(10)
            for _, row in sample.iterrows():
                diff = row["db_value"] - row["source_value"]
                print(
                    f"      {row['date']} | BD={row['db_value']:.4f} | "
                    f"FRED={row['source_value']:.4f} | diff={diff:+.4f}"
                )
            if len(col_rows) > 10:
                print(f"      ... y {len(col_rows) - 10} más.")


def main(argv: Optional[List[str]] = None) -> int:
    args = _parse_args(argv)
    try:
        start = date.fromisoformat(args.start)
        end = date.fromisoformat(args.end)
    except ValueError as exc:
        print(f"Fecha inválida en --start/--end: {exc}", file=sys.stderr)
        return 2
    if start > end:
        print(f"--start ({start}) es posterior a --end ({end}).", file=sys.stderr)
        return 2

    print(
        f"Comparando {args.ticker} en [{start}, {end}] contra FRED "
        f"(tolerancia={args.tolerance}) ..."
    )
    diff = find_macro_discrepancies(
        db_url=args.db_url,
        ticker=args.ticker,
        start=start,
        end=end,
        tolerance=args.tolerance,
    )

    if diff.empty:
        print("Sin discrepancias — nada que rellenar, nada que reportar.")
        return 0

    to_fill = diff[diff["kind"] == "null_in_db"]
    to_report = diff[diff["kind"] == "mismatch"]
    to_fix_mismatch = (
        to_report[to_report["column"] == FIX_MISMATCHES_COLUMN]
        if args.fix_mismatches
        else to_report.iloc[0:0]
    )

    _print_section("NULL A RELLENAR (fuente: FRED)", to_fill, show_values=False)
    _print_section(
        "VALORES NO-NULL QUE NO COINCIDEN CON FRED (solo informe — NO se tocan)",
        to_report,
        show_values=True,
    )
    if args.fix_mismatches:
        _print_section(
            f"MISMATCHES DE {FIX_MISMATCHES_COLUMN} A CORREGIR (--fix-mismatches, fuente: FRED)",
            to_fix_mismatch,
            show_values=True,
        )

    if args.dry_run:
        msg = f"\nDRY RUN — {len(to_fill)} celdas NULL se rellenarían"
        if args.fix_mismatches:
            msg += (
                f", {len(to_fix_mismatch)} mismatches de "
                f"{FIX_MISMATCHES_COLUMN} se corregirían"
            )
        msg += ". No se ha escrito nada."
        print(msg)
        return 0

    if to_fill.empty and to_fix_mismatch.empty:
        print("\nNada que rellenar ni corregir.")
        return 0

    engine = create_engine(args.db_url, pool_pre_ping=True)
    try:
        n_written = _apply_backfill(engine, args.ticker, to_fill)
        n_fixed = (
            _apply_mismatch_fix(engine, args.ticker, to_fix_mismatch)
            if args.fix_mismatches
            else 0
        )
    finally:
        engine.dispose()

    print(f"\n[OK] {n_written} celdas NULL rellenadas en market_features.")
    if n_written != len(to_fill):
        print(
            f"[AVISO] Se esperaban {len(to_fill)} escrituras y se hicieron "
            f"{n_written} — alguna celda pudo haberse rellenado ya entre la "
            f"lectura y la escritura (idempotencia, no un error)."
        )
    if args.fix_mismatches:
        print(f"[OK] {n_fixed} mismatches de {FIX_MISMATCHES_COLUMN} corregidos.")
        if n_fixed != len(to_fix_mismatch):
            print(
                f"[AVISO] Se esperaban {len(to_fix_mismatch)} correcciones y se "
                f"hicieron {n_fixed} — alguna celda pudo haber cambiado ya entre "
                f"la lectura y la escritura (idempotencia, no un error)."
            )
    return 0


if __name__ == "__main__":
    sys.exit(main())
