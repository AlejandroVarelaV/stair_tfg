"""Exporta las tablas y vistas del pipeline a un único .xlsx (una hoja por tabla).

Versión optimizada en memoria: usa el modo write_only de openpyxl para no
mantener todas las celdas de todas las hojas en RAM hasta el final del export
(el ExcelWriter por defecto de pandas sí lo hace, y con tablas grandes/anchas
puede agotar la memoria del proceso).

Uso:
    python export_to_xlsx.py                                  # default
    python export_to_xlsx.py --output exports/snapshot.xlsx
    python export_to_xlsx.py --tables market_features model_runs
    DATABASE_URL=postgresql:///market_data python export_to_xlsx.py

Requisitos: pandas, sqlalchemy, psycopg2, openpyxl (los mismos que antes).
"""
from __future__ import annotations
import traceback
import argparse
import gc
import math
import os
import sys
import json
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
from openpyxl import Workbook
from sqlalchemy import create_engine, inspect, text

# Tablas y vistas a exportar. El orden marca el orden de las hojas en el xlsx.
DEFAULT_TABLES: list[str] = [
    "market_features",
    "model_runs",
    "model_runs_best",
    "model_runs_comparison",
    "model_performance_by_period",
    "model_shap_importance",
    #"news_sentiment_raw",
    "pipeline_runs",
    "validation_summary",
]


def sheet_name(table: str) -> str:
    """Excel limita los nombres de hoja a 31 caracteres."""
    return table[:31]


def to_native(value):
    """Convierte tipos numpy/pandas (int64, Timestamp con tz, NaN...) a tipos
    nativos de Python que openpyxl en modo write_only maneja sin problemas."""
    if value is None:
        return None
    if isinstance(value, float) and math.isnan(value):
        return None
    if isinstance(value, pd.Timestamp):
        if pd.isna(value):
            return None
        value = value.to_pydatetime()
    if isinstance(value, datetime) and value.tzinfo is not None:
        value = value.astimezone(timezone.utc).replace(tzinfo=None)
    if isinstance(value, np.integer):
        return int(value)
    if isinstance(value, np.floating):
        v = float(value)
        return None if math.isnan(v) else v
    if isinstance(value, np.bool_):
        return bool(value)
        
    # --- NUEVA CORRECCIÓN PARA COLUMNAS JSON/JSONB ---
    if isinstance(value, (dict, list)):
        return json.dumps(value, ensure_ascii=False)
    # -------------------------------------------------
    
    return value

def export_table(engine, table: str, ws) -> tuple[int, int]:
    # 1. Congelamos la cabecera antes de insertar filas
    ws.freeze_panes = "A2"  
    
    n_rows = 0
    n_cols = 0
    first_chunk = True

    # Abrimos una conexión explícita con 'stream_results=True' (Server-side cursor)
    # Esto obliga a Postgres a enviarnos los datos poco a poco en lugar de todos juntos
    with engine.connect() as conn:
        conn = conn.execution_options(stream_results=True)
        
        # Agregamos chunksize=10000 para procesar la tabla en bloques
        for chunk in pd.read_sql(text(f'SELECT * FROM "{table}"'), conn, chunksize=10000):
            if first_chunk:
                ws.append(list(chunk.columns))
                n_cols = len(chunk.columns)
                first_chunk = False
            
            for row in chunk.itertuples(index=False, name=None):
                ws.append([to_native(v) for v in row])
                n_rows += 1
            
            # Forzamos la limpieza de la RAM de este bloque antes de ir a por el siguiente
            del chunk
            gc.collect()

    return n_rows, n_cols


def export(db_url: str, output: Path, tables: list[str]) -> None:
    engine = create_engine(db_url)

    inspector = inspect(engine)
    existing = set(inspector.get_table_names()) | set(inspector.get_view_names())
    missing = [t for t in tables if t not in existing]
    if missing:
        print(f"Aviso: estas relaciones no existen en BD y se omitirán: {missing}")

    output.parent.mkdir(parents=True, exist_ok=True)

    wb = Workbook(write_only=True)

    meta = wb.create_sheet(title="_meta")
    meta.append(["campo", "valor"])
    meta.append(["fecha_export", datetime.now(timezone.utc).isoformat(timespec="seconds") + "Z"])
    meta.append(["db_url", db_url])
    meta.append(["n_relaciones", str(len([t for t in tables if t in existing]))])
    # (Retirado meta.close() ya que write_only no lo requiere por hoja)

    for table in tables:
        if table not in existing:
            continue
        ws = wb.create_sheet(title=sheet_name(table))
        n_rows, n_cols = export_table(engine, table, ws)
        print(f"  ok   {table:36s}  {n_rows:>7,} filas × {n_cols:>3} cols")

    wb.save(output)
    wb.close() # Este sí lo dejamos para cerrar el archivo general de manera limpia
    print(f"\nEscrito: {output.resolve()}  ({output.stat().st_size / 1024:.1f} KB)")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--db-url",
        default=os.environ.get("DATABASE_URL", "postgresql:///market_data"),
        help="URL SQLAlchemy. Default: $DATABASE_URL o postgresql:///market_data",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("exports/market_data.xlsx"),
        help="Ruta del .xlsx de salida. Default: exports/market_data.xlsx",
    )
    parser.add_argument(
        "--tables",
        nargs="+",
        default=DEFAULT_TABLES,
        help="Tablas/vistas a exportar. Default: las 9 del pipeline.",
    )
    args = parser.parse_args()

    try:
        export(args.db_url, args.output, args.tables)
    except Exception as exc:
        print("ERROR detectado en el proceso:", file=sys.stderr)
        traceback.print_exc()  # Esto te mostrará el árbol completo del error si algo falla
        sys.exit(1)


if __name__ == "__main__":
    main()
    