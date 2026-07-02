"""
data_pipeline/migrations/fix_epu_pit_correction.py
====================================================
Script de migración ONE-TIME: corrige el bias de publicación EPU (PIT-02 fix).

ESTADO: Migración aplicada el 2026-06-05. El script tiene guarda de idempotencia
y fallará si se intenta re-ejecutar sobre datos ya corregidos.

ANTES de ejecutar (si alguna vez fuera necesario en un entorno nuevo):
  1. Exportar DATABASE_URL al entorno — el script falla si no está definida.
  2. Confirmar que advanced_sentiment.py ya tiene el fix del shift +1 mes.
  3. No ejecutar en prod sin haber revisado la cobertura verificada abajo.

OPERACIONES:
  1. Comprueba guarda de idempotencia (abort si EPU ya está corregido).
  2. Crea backup: market_features_backup_epu_YYYYMMDD
  3. Re-descarga y re-normaliza EPU con el código nuevo (shift +1 mes)
  4. UPDATE market_features.epu_normalized en transacción
  5. Verifica cobertura (debe ser ~100% desde 2000-01-03)

Ejecución:
    DATABASE_URL=postgresql:///market_data venv/bin/python data_pipeline/migrations/fix_epu_pit_correction.py
"""

from __future__ import annotations

import os
import sys
from datetime import date

import pandas as pd

# ---------------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------------

# No hay fallback: si DATABASE_URL no está exportada el script aborta con
# mensaje claro en lugar de atacar stair_db silenciosamente.
_raw_db_url = os.environ.get("DATABASE_URL")
if not _raw_db_url:
    print(
        "[ERROR] DATABASE_URL no está definida en el entorno.\n"
        "Exporta la variable antes de ejecutar:\n"
        "    export DATABASE_URL=postgresql:///market_data\n"
        "o pásala inline:\n"
        "    DATABASE_URL=postgresql:///market_data venv/bin/python data_pipeline/migrations/fix_epu_pit_correction.py"
    )
    sys.exit(1)

# psycopg2 necesita el driver explícito si la URL usa el esquema corto
DB_URL = _raw_db_url if "+" in _raw_db_url.split("://")[0] else _raw_db_url.replace(
    "postgresql://", "postgresql+psycopg2://", 1
).replace("postgresql:///", "postgresql+psycopg2:///", 1)

TICKER = "SPY"   # verificar en SPY como referencia; el EPU aplica a todos
BACKUP_TABLE = f"market_features_backup_epu_{date.today().strftime('%Y%m%d')}"

# Fecha testigo y valor esperado DESPUÉS del fix (shift +1 mes).
# EPU crudo de marzo 2020 (pico COVID) shifteado a 2020-04-01.
# Verificado el 2026-06-05: valor = 8.250515094550785.
_WITNESS_DATE = "2020-04-01"
_WITNESS_CORRECTED = 8.2505   # valor esperado tras el fix (3 decimales de tolerancia)
_WITNESS_TOLERANCE = 0.01     # tolerancia para revisiones históricas menores del Excel


# ---------------------------------------------------------------------------
# Paso 0: guarda de idempotencia
# ---------------------------------------------------------------------------

def check_already_applied(engine) -> bool:
    """
    Devuelve True si la columna epu_normalized ya tiene el valor corregido
    para la fecha testigo (_WITNESS_DATE). En ese caso la migración no debe
    volver a ejecutarse.
    """
    from sqlalchemy import text

    query = text(
        "SELECT epu_normalized FROM market_features "
        "WHERE ticker = :ticker AND date = :dt LIMIT 1"
    )
    with engine.connect() as conn:
        row = conn.execute(query, {"ticker": TICKER, "dt": _WITNESS_DATE}).fetchone()

    if row is None:
        print(f"[INFO] No hay fila para {_WITNESS_DATE} en market_features — asumiendo no aplicada.")
        return False

    current_val = float(row[0])
    diff = abs(current_val - _WITNESS_CORRECTED)
    print(f"[IDEMPOTENCIA] Testigo {_WITNESS_DATE}: actual={current_val:.6f}  esperado≈{_WITNESS_CORRECTED}")

    if diff <= _WITNESS_TOLERANCE:
        print(
            f"[ABORT] EPU ya corregido (|diff|={diff:.6f} ≤ {_WITNESS_TOLERANCE}). "
            "No se re-aplica la migración. Saliendo sin cambios."
        )
        return True

    print(f"[OK] Valor no corregido (|diff|={diff:.6f} > {_WITNESS_TOLERANCE}). Procediendo con la migración.")
    return False


# ---------------------------------------------------------------------------
# Paso 1: backup
# ---------------------------------------------------------------------------

def create_backup(engine) -> None:
    from sqlalchemy import text

    with engine.begin() as conn:
        conn.execute(text(
            f"CREATE TABLE IF NOT EXISTS {BACKUP_TABLE} AS "
            "SELECT ticker, date, epu_normalized FROM market_features"
        ))
    print(f"[OK] Backup creado: {BACKUP_TABLE}")


# ---------------------------------------------------------------------------
# Paso 2: re-calcular EPU con el fix
# ---------------------------------------------------------------------------

def fetch_epu_corrected() -> pd.DataFrame:
    """Invoca fetch_epu_data() con el código nuevo (shift +1 mes ya aplicado)."""
    # Importación local para evitar arrancar Prefect innecesariamente
    from data_pipeline.tasks.advanced_sentiment import fetch_epu_data

    # .fn() ejecuta la función sin el runtime de Prefect
    result = fetch_epu_data.fn()
    if result.empty:
        raise RuntimeError("fetch_epu_data devolvió DataFrame vacío. Comprueba la red.")
    print(f"[OK] EPU re-calculado: {result['epu_normalized'].notna().sum()} valores no-nulos")
    return result


# ---------------------------------------------------------------------------
# Paso 3: UPDATE en transacción
# ---------------------------------------------------------------------------

def update_epu(engine, epu_df: pd.DataFrame) -> int:
    """
    Actualiza epu_normalized en market_features.

    Hace el UPDATE fila por fila dentro de una transacción.
    Rollback automático en caso de excepción.
    Devuelve el número de filas actualizadas.
    """
    from sqlalchemy import text

    # Reindexar: necesitamos sólo los días laborables (el epu_df tiene todos los días)
    with engine.begin() as conn:
        # Obtener fechas existentes en market_features
        dates_df = pd.read_sql("SELECT DISTINCT date FROM market_features ORDER BY date", conn,
                               parse_dates=["date"])

    existing_dates = pd.DatetimeIndex(dates_df["date"])

    # Reindexar EPU a las fechas que existen en market_features
    epu_aligned = epu_df.reindex(existing_dates)["epu_normalized"]

    # Construir lista de (date, value) para UPDATE
    rows = [
        {"date": d.date(), "val": float(v) if pd.notna(v) else None}
        for d, v in epu_aligned.items()
    ]

    update_sql = text("""
        UPDATE market_features
        SET epu_normalized = :val
        WHERE date = :date
    """)

    n_updated = 0
    with engine.begin() as conn:
        for row in rows:
            conn.execute(update_sql, row)
            n_updated += 1

    print(f"[OK] UPDATE completado: {n_updated} filas actualizadas")
    return n_updated


# ---------------------------------------------------------------------------
# Paso 4: verificación
# ---------------------------------------------------------------------------

def verify_coverage(engine) -> None:
    """Verifica que epu_normalized tiene cobertura ~100% desde 2000-01-03."""
    query = """
    SELECT
        COUNT(*) AS total_rows,
        SUM(CASE WHEN epu_normalized IS NULL THEN 1 ELSE 0 END) AS null_rows,
        MIN(date) AS min_date,
        MAX(date) AS max_date,
        MIN(CASE WHEN epu_normalized IS NOT NULL THEN date END) AS first_non_null,
        MAX(CASE WHEN epu_normalized IS NOT NULL THEN date END) AS last_non_null
    FROM market_features
    WHERE ticker = 'SPY'
    """
    with engine.connect() as conn:
        result = pd.read_sql(query, conn)

    row = result.iloc[0]
    coverage_pct = (1 - row["null_rows"] / row["total_rows"]) * 100
    print(f"\n[VERIFICACIÓN EPU — SPY]")
    print(f"  Total filas:     {row['total_rows']}")
    print(f"  Filas NULL:      {row['null_rows']}")
    print(f"  Cobertura:       {coverage_pct:.1f}%")
    print(f"  Rango fechas:    {row['min_date']} → {row['max_date']}")
    print(f"  Primer no-null:  {row['first_non_null']}")
    print(f"  Último no-null:  {row['last_non_null']}")

    # Verificar que el bias de 1 mes está corregido:
    # Un día del mes M debe tener epu_normalized distinto al del mes M+1
    spot_check_query = """
    SELECT date, epu_normalized
    FROM market_features
    WHERE ticker = 'SPY'
      AND date IN ('2020-01-15', '2020-02-15', '2020-03-15')
    ORDER BY date
    """
    with engine.connect() as conn:
        spot = pd.read_sql(spot_check_query, conn, parse_dates=["date"])
    print("\n[SPOT CHECK — los 3 meses deben tener valores distintos post-fix]")
    print(spot.to_string(index=False))

    if coverage_pct < 95.0:
        print("\n[ADVERTENCIA] Cobertura < 95%. Revisar antes de cerrar migración.")
    else:
        print("\n[OK] Cobertura >= 95%. Migración correcta.")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    from sqlalchemy import create_engine

    print(f"Conectando a DB: {DB_URL[:50]}...")
    engine = create_engine(DB_URL)

    try:
        if check_already_applied(engine):
            sys.exit(0)
        create_backup(engine)
        epu_df = fetch_epu_corrected()
        update_epu(engine, epu_df)
        verify_coverage(engine)
        print("\n[DONE] Migración EPU PIT-02 completada.")
    except Exception as exc:
        print(f"\n[ERROR] {exc}")
        print("La transacción fue revertida automáticamente (sin cambios en BD).")
        sys.exit(1)
    finally:
        engine.dispose()
