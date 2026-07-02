"""
scripts/diagnostics/probe_gdelt_bq.py
======================================
Dry-run de coste para el backfill histórico de GDELT GKG via BigQuery.

Ejecutar ANTES de implementar nada en producción para confirmar que el
coste estimado es aceptable (objetivo: < 800 GB escaneados en total).

Uso:
    python scripts/diagnostics/probe_gdelt_bq.py

Requisitos previos:
    - GOOGLE_APPLICATION_CREDENTIALS apuntando al service account JSON
    - GOOGLE_CLOUD_PROJECT configurado
    - pip install google-cloud-bigquery

Salida esperada:
    === GDELT BigQuery Cost Probe ===
    Probe 1 — 1 día (2024-01-15)
      Bytes processed: X.XX GB
    Probe 2 — 1 mes (2024-01-01 → 2024-02-01)
      Bytes processed: XX.XX GB
    Probe 3 — 1 año (2023-01-01 → 2024-01-01)
      Bytes processed: XXX.XX GB

    --- Extrapolación backfill completo 2015-2026 (131 meses) ---
    Estimación total (basada en probe mensual): XXX.XX GB
    Coste estimado (sobre free tier 1TB/mes):   $X.XX USD
    ¿Dentro del umbral de 800 GB?:              SI / NO
"""

from __future__ import annotations

import os
import sys
from datetime import date

try:
    from google.cloud import bigquery
except ImportError:
    print("ERROR: google-cloud-bigquery no está instalado.")
    print("Ejecuta: pip install google-cloud-bigquery")
    sys.exit(1)

GKG_TABLE = "gdelt-bq.gdeltv2.gkg_partitioned"
MAX_BYTES_WARNING = 800_000_000_000  # 800 GB

FINANCIAL_SOURCES = [
    "reuters.com", "bloomberg.com", "wsj.com", "ft.com",
    "marketwatch.com", "cnbc.com", "nytimes.com", "forbes.com",
    "businessinsider.com", "seekingalpha.com", "barrons.com",
    "investors.com", "thestreet.com", "morningstar.com",
    "fool.com", "zerohedge.com", "yahoo.com",
]

QUERY_TEMPLATE = """
SELECT
  PARSE_TIMESTAMP('%Y%m%d%H%M%S', CAST(DATE AS STRING)) AS published_at,
  DocumentIdentifier AS url,
  SourceCommonName AS source_publisher,
  CAST(SPLIT(V2Tone, ',')[OFFSET(0)] AS FLOAT64) AS avg_tone,
  CAST(SPLIT(V2Tone, ',')[OFFSET(6)] AS FLOAT64) AS word_count,
  V2Organizations,
  Extras
FROM `{table}`
WHERE _PARTITIONTIME >= TIMESTAMP(@start_date)
  AND _PARTITIONTIME <  TIMESTAMP(@end_date)
  AND SourceCommonName IN UNNEST(@financial_sources)
  AND (
    V2Themes LIKE '%ECON_STOCKMARKET%'
    OR V2Themes LIKE '%BUS_STOCK_MARKET%'
    OR V2Organizations LIKE '%S&P 500%'
    OR V2Organizations LIKE '%Standard & Poor%'
  )
""".format(table=GKG_TABLE)


def estimate_bytes(
    client: "bigquery.Client",
    start_date: str,
    end_date: str,
) -> int:
    """Dry-run: devuelve bytes que serían procesados sin ejecutar la query."""
    job_config = bigquery.QueryJobConfig(
        dry_run=True,
        use_query_cache=False,
        query_parameters=[
            bigquery.ScalarQueryParameter("start_date", "STRING", start_date),
            bigquery.ScalarQueryParameter("end_date", "STRING", end_date),
            bigquery.ArrayQueryParameter("financial_sources", "STRING", FINANCIAL_SOURCES),
        ],
    )
    job = client.query(QUERY_TEMPLATE, job_config=job_config)
    return job.total_bytes_processed


def fmt_gb(n_bytes: int) -> str:
    return f"{n_bytes / 1e9:.2f} GB"


def main() -> None:
    project = os.environ.get("GOOGLE_CLOUD_PROJECT")
    if not project:
        print("ERROR: GOOGLE_CLOUD_PROJECT no está configurado en el entorno.")
        print("Añade a .env: GOOGLE_CLOUD_PROJECT=<tu-project-id>")
        sys.exit(1)

    try:
        client = bigquery.Client(project=project)
    except Exception as exc:
        print(f"ERROR al crear cliente BigQuery: {exc}")
        print("Asegúrate de que GOOGLE_APPLICATION_CREDENTIALS apunta al JSON correcto.")
        sys.exit(1)

    print("=== GDELT BigQuery Cost Probe ===")
    print(f"Project: {client.project}")
    print(f"Table:   {GKG_TABLE}")
    print()

    probes = [
        ("1 día  (2024-01-15)", "2024-01-15", "2024-01-16"),
        ("1 mes  (2024-01-01 → 2024-02-01)", "2024-01-01", "2024-02-01"),
        ("1 año  (2023-01-01 → 2024-01-01)", "2023-01-01", "2024-01-01"),
    ]

    monthly_bytes = None

    for label, start, end in probes:
        try:
            n_bytes = estimate_bytes(client, start, end)
            print(f"Probe — {label}")
            print(f"  Bytes procesados: {fmt_gb(n_bytes)}")
            if "mes" in label:
                monthly_bytes = n_bytes
        except Exception as exc:
            print(f"Probe — {label}: ERROR — {exc}")

    print()
    print("--- Extrapolación backfill completo 2015-01-01 → 2026-06-01 (131 meses) ---")

    if monthly_bytes is not None:
        total_estimated = monthly_bytes * 131
        free_tier_tb = 1_000_000_000_000
        billable = max(0, total_estimated - free_tier_tb)
        cost_usd = (billable / 1e12) * 6.25  # $6.25 por TB sobre free tier

        print(f"  Estimación total (131 × mensual): {fmt_gb(total_estimated)}")
        print(f"  Free tier mensual (1 TB):          {fmt_gb(free_tier_tb)}")
        print(f"  Bytes billables estimados:          {fmt_gb(billable)}")
        print(f"  Coste estimado sobre free tier:     ${cost_usd:.2f} USD")

        if total_estimated > MAX_BYTES_WARNING:
            print()
            print("  ⚠️  SUPERA el umbral de 800 GB.")
            print("  Sugerencias para reducir el coste:")
            print("    1. Reducir la lista de financial_sources (más estricta).")
            print("    2. Ejecutar el backfill en múltiples meses separados por sesiones.")
            print("    3. Añadir filtro de temas más estricto (solo ECON_STOCKMARKET).")
            print("  No avanzar a Fase 1 sin revisar los filtros.")
        else:
            print()
            print("  ✅ Dentro del umbral de 800 GB. Seguro proceder a Fase 1.")
    else:
        print("  No se pudo estimar (probe mensual falló).")
        print("  Ejecuta manualmente una vez que la autenticación esté configurada.")

    print()
    print("Nota: estos son dry-runs — no se ejecuta ni se cobra ninguna query real.")
    print("Copia el output de este script en PLAN_B_GDELT.md sección 3 antes de continuar.")


if __name__ == "__main__":
    main()
