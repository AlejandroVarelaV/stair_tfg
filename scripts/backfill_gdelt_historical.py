"""
scripts/backfill_gdelt_historical.py
======================================
Backfill histórico de noticias GDELT desde 2015-01-01 hasta hoy.

Itera mes a mes (131 meses entre 2015-01 y 2026-06), ejecutando una query
BigQuery por mes. Esto mantiene cada chunk en ~20-50 GB de scan y
~50-150K artículos en memoria — manejable sin OOM.

El coste total estimado es $9.82 USD (cubierto íntegramente por el crédito
de $300 del free trial de GCP). Ver PLAN_B_GDELT.md sección 3 para desglose.

Características:
  - Idempotente: re-ejecutar no duplica filas (UNIQUE constraint de mig. 018)
  - Progress bar con tqdm: muestra meses completados
  - Cost tracking: acumula GB escaneados y coste estimado
  - --dry-run: estima el coste total sin ejecutar ninguna query real
  - --start-date / --end-date: permite backfill parcial o incremental

Uso:
    # Backfill completo 2015-2026 (una sola sesión, ~$9.82)
    python scripts/backfill_gdelt_historical.py

    # Solo un rango específico
    python scripts/backfill_gdelt_historical.py \\
        --start-date 2020-01-01 --end-date 2023-01-01

    # Estimación de coste sin ejecutar
    python scripts/backfill_gdelt_historical.py --dry-run

Requisitos previos:
    - GOOGLE_APPLICATION_CREDENTIALS=/path/to/gdelt-tfg-key.json
    - GOOGLE_CLOUD_PROJECT=sp500-analyst-tfg
    - DATABASE_URL=postgresql:///market_data
    - pip install google-cloud-bigquery google-cloud-bigquery-storage pyarrow tqdm
"""

from __future__ import annotations

import argparse
import logging
import os
import sys
from datetime import date
from pathlib import Path

# Añadir el directorio raíz al path para imports del proyecto
_REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(_REPO_ROOT))

try:
    from dotenv import load_dotenv
    load_dotenv(_REPO_ROOT / ".env")
except ImportError:
    pass

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  %(levelname)-8s  %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
logger = logging.getLogger("backfill_gdelt")

# Constantes de coste BigQuery
_BYTES_PER_TB = 1_000_000_000_000
_FREE_TIER_TB = 1.0           # 1 TB/mes gratis
_COST_PER_TB_USD = 6.25       # $6.25 por TB sobre el free tier

# Límite de bytes por query mensual.
# El probe midió ~19.63 GB/mes; 30 GB da margen del 50%.
_MAX_BYTES_PER_MONTH = 50_000_000_000

# Threshold de alerta total (no aborta, solo avisa)
_WARN_TOTAL_BYTES = 3_000_000_000_000  # 3 TB


def _build_month_ranges(start: date, end: date) -> list[tuple[date, date]]:
    """Genera rangos mensuales [mes_inicio, mes_fin_exclusivo) desde start hasta end.

    Siempre produce límites en el primer día del mes para que BigQuery
    cachee el plan de la query entre runs idénticos. El primer y último
    chunk se recortan al rango solicitado si start/end caen a mitad de mes.
    """
    ranges = []
    # Empezar en el primer día del mes de start
    current = date(start.year, start.month, 1)

    while current < end:
        # Primer día del mes siguiente
        if current.month == 12:
            next_month = date(current.year + 1, 1, 1)
        else:
            next_month = date(current.year, current.month + 1, 1)

        range_start = max(current, start)
        range_end   = min(next_month, end)

        if range_start < range_end:
            ranges.append((range_start, range_end))

        current = next_month

    return ranges


def _estimate_month_bytes(client, month_start: date, month_end: date) -> int:
    """Dry-run de una query mensual. Devuelve bytes estimados sin ejecutar."""
    from data_pipeline.tasks.gdelt_news import (
        _GKG_QUERY,
        _DEFAULT_FINANCIAL_SOURCES,
        estimate_query_cost,
    )
    try:
        from google.cloud import bigquery
    except ImportError as exc:
        raise ImportError(
            "Instala google-cloud-bigquery: pip install google-cloud-bigquery"
        ) from exc

    params = [
        bigquery.ScalarQueryParameter("start_date", "STRING", str(month_start)),
        bigquery.ScalarQueryParameter("end_date",   "STRING", str(month_end)),
        bigquery.ArrayQueryParameter("financial_sources", "STRING", _DEFAULT_FINANCIAL_SOURCES),
    ]
    return estimate_query_cost(client, _GKG_QUERY, params)


def run_backfill(
    start: date,
    end: date,
    db_url: str,
    dry_run: bool = False,
    max_bytes_per_month: int = _MAX_BYTES_PER_MONTH,
) -> None:
    """Ejecuta el backfill mes a mes desde start hasta end."""
    try:
        from tqdm import tqdm
    except ImportError:
        logger.warning("tqdm no instalado. Progress bar desactivado. pip install tqdm")
        tqdm = None

    from data_pipeline.tasks.gdelt_news import fetch_gdelt_news, _get_bq_client

    client = _get_bq_client()
    month_ranges = _build_month_ranges(start, end)

    if not month_ranges:
        logger.info("Rango vacío: %s → %s. Nada que hacer.", start, end)
        return

    logger.info(
        "Iniciando backfill GDELT: %s → %s (%d meses). dry_run=%s",
        start, end, len(month_ranges), dry_run,
    )

    total_bytes_scanned = 0
    total_articles = 0
    total_days = 0
    errors: list[tuple[str, str]] = []

    iterator = (
        tqdm(month_ranges, unit="mes", desc="GDELT backfill (monthly)")
        if tqdm else month_ranges
    )

    for month_start, month_end in iterator:
        month_label = month_start.strftime("%Y-%m")

        if dry_run:
            try:
                estimated = _estimate_month_bytes(client, month_start, month_end)
                total_bytes_scanned += estimated
                logger.info(
                    "[%s] Dry-run: %.2f GB estimados",
                    month_label, estimated / 1e9,
                )
            except Exception as exc:
                logger.error("[%s] Error en dry-run: %s", month_label, exc)
                errors.append((month_label, str(exc)))
            continue

        # Ejecución real
        try:
            agg_df = fetch_gdelt_news.__wrapped__(
                market_ticker="SPY",
                start_date=month_start,
                end_date=month_end,
                db_url=db_url,
                max_bytes_billed=max_bytes_per_month,
            )
            days_this_month     = len(agg_df) if not agg_df.empty else 0
            articles_this_month = (
                int(agg_df["news_article_count"].sum()) if not agg_df.empty else 0
            )

            total_days     += days_this_month
            total_articles += articles_this_month

            logger.info(
                "[%s] OK — %d días con noticias, %d artículos",
                month_label, days_this_month, articles_this_month,
            )
        except Exception as exc:
            logger.error("[%s] ERROR: %s", month_label, exc)
            errors.append((month_label, str(exc)))

    # Resumen final
    print()
    print("=" * 60)
    print("GDELT Backfill — Resumen")
    print("=" * 60)
    print(f"  Rango:          {start} → {end}")
    print(f"  Meses:          {len(month_ranges)}")

    if dry_run:
        total_tb = total_bytes_scanned / _BYTES_PER_TB
        billable_tb = max(0, total_tb - _FREE_TIER_TB)
        cost_usd = billable_tb * _COST_PER_TB_USD
        print(f"  [DRY-RUN] Bytes estimados: {total_bytes_scanned / 1e9:.1f} GB")
        print(f"  Free tier (1 TB/mes):      {min(total_tb, _FREE_TIER_TB) * 1000:.1f} GB usado")
        print(f"  Coste estimado:            ${cost_usd:.2f} USD")
        if total_bytes_scanned > _WARN_TOTAL_BYTES:
            print("  ⚠️  Supera los 3 TB de referencia. Revisar filtros.")
        else:
            print("  ✅ Dentro del presupuesto estimado.")
    else:
        print(f"  Meses procesados: {len(month_ranges) - len(errors)}/{len(month_ranges)}")
        print(f"  Días con datos:   {total_days}")
        print(f"  Artículos:        {total_articles}")
        if errors:
            print(f"  ❌ Errores en {len(errors)} mes(es):")
            for month, msg in errors:
                print(f"     {month}: {msg}")
        else:
            print("  ✅ Completado sin errores.")
    print("=" * 60)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Backfill histórico de noticias GDELT (2015+) vía BigQuery",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__,
    )
    parser.add_argument(
        "--start-date",
        type=lambda s: date.fromisoformat(s),
        default=date(2015, 1, 1),
        help="Fecha de inicio (ISO format, default: 2015-01-01)",
    )
    parser.add_argument(
        "--end-date",
        type=lambda s: date.fromisoformat(s),
        default=date.today(),
        help="Fecha de fin exclusiva (ISO format, default: hoy)",
    )
    parser.add_argument(
        "--max-bytes",
        type=int,
        default=_MAX_BYTES_PER_MONTH,
        help=f"Límite de bytes por query mensual (default: {_MAX_BYTES_PER_MONTH // 1_000_000_000} GB)",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Estima el coste total sin ejecutar queries reales",
    )
    parser.add_argument(
        "--db-url",
        default=os.environ.get("DATABASE_URL", "postgresql:///market_data"),
        help="SQLAlchemy DB URL (default: $DATABASE_URL o postgresql:///market_data)",
    )

    args = parser.parse_args()

    if not os.environ.get("GOOGLE_APPLICATION_CREDENTIALS"):
        logger.error(
            "GOOGLE_APPLICATION_CREDENTIALS no está configurado. "
            "Añade al .env: GOOGLE_APPLICATION_CREDENTIALS=/path/to/gdelt-tfg-key.json"
        )
        sys.exit(1)

    if not os.environ.get("GOOGLE_CLOUD_PROJECT"):
        logger.error(
            "GOOGLE_CLOUD_PROJECT no está configurado. "
            "Añade al .env: GOOGLE_CLOUD_PROJECT=sp500-analyst-tfg"
        )
        sys.exit(1)

    run_backfill(
        start=args.start_date,
        end=args.end_date,
        db_url=args.db_url,
        dry_run=args.dry_run,
        max_bytes_per_month=args.max_bytes,
    )


if __name__ == "__main__":
    main()
