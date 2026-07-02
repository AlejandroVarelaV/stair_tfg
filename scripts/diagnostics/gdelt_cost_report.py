"""
scripts/diagnostics/gdelt_cost_report.py
==========================================
Consulta INFORMATION_SCHEMA.JOBS_BY_USER para reportar el historial de
jobs BigQuery con bytes procesados y coste estimado.

Útil para auditar el consumo real del backfill histórico y el pipeline
diario, y para defender la decisión arquitectónica en la memoria del TFG.

Uso:
    python scripts/diagnostics/gdelt_cost_report.py
    python scripts/diagnostics/gdelt_cost_report.py --last-n-jobs 50
    python scripts/diagnostics/gdelt_cost_report.py --output gdelt_backfill_cost.md

Requisitos:
    - GOOGLE_APPLICATION_CREDENTIALS=/path/to/gdelt-tfg-key.json
    - GOOGLE_CLOUD_PROJECT=sp500-analyst-tfg
    - pip install google-cloud-bigquery
"""

from __future__ import annotations

import argparse
import os
import sys
from datetime import datetime, timezone
from pathlib import Path

_REPO_ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(_REPO_ROOT))

try:
    from dotenv import load_dotenv
    load_dotenv(_REPO_ROOT / ".env")
except ImportError:
    pass

_BYTES_PER_TB = 1_000_000_000_000
_FREE_TIER_TB = 1.0
_COST_PER_TB_USD = 6.25

# INFORMATION_SCHEMA.JOBS_BY_USER devuelve los jobs del usuario actual
_COST_QUERY = """
SELECT
  creation_time,
  job_id,
  job_type,
  state,
  total_bytes_processed,
  total_bytes_billed,
  ROUND(total_bytes_billed / 1e9, 3) AS gb_billed,
  CASE
    WHEN total_bytes_billed > 1e12
    THEN ROUND((total_bytes_billed - 1e12) / 1e12 * 6.25, 4)
    ELSE 0
  END AS cost_usd_estimate,
  SUBSTR(query, 1, 120) AS query_preview
FROM `region-us`.INFORMATION_SCHEMA.JOBS_BY_USER
WHERE creation_time >= TIMESTAMP_SUB(CURRENT_TIMESTAMP(), INTERVAL @days_back DAY)
  AND job_type = 'QUERY'
  AND state = 'DONE'
ORDER BY creation_time DESC
LIMIT @limit
"""


def run_cost_report(
    project: str,
    last_n_days: int = 90,
    last_n_jobs: int = 100,
) -> dict:
    """Ejecuta el reporte de coste y devuelve los datos como dict."""
    try:
        from google.cloud import bigquery
    except ImportError as exc:
        print("ERROR: google-cloud-bigquery no instalado. pip install google-cloud-bigquery")
        sys.exit(1)

    client = bigquery.Client(project=project)
    params = [
        bigquery.ScalarQueryParameter("days_back", "INT64", last_n_days),
        bigquery.ScalarQueryParameter("limit",     "INT64", last_n_jobs),
    ]
    job_config = bigquery.QueryJobConfig(query_parameters=params)

    try:
        df = client.query(_COST_QUERY, job_config=job_config).to_dataframe()
    except Exception as exc:
        print(f"ERROR ejecutando reporte: {exc}")
        print("Asegúrate de que el service account tiene roles/bigquery.resourceViewer")
        sys.exit(1)

    total_gb   = df["gb_billed"].sum() if not df.empty else 0.0
    total_cost = df["cost_usd_estimate"].sum() if not df.empty else 0.0

    return {
        "project":     project,
        "jobs":        df,
        "total_gb":    total_gb,
        "total_cost":  total_cost,
        "n_jobs":      len(df),
    }


def print_report(data: dict) -> None:
    df = data["jobs"]
    print(f"\n=== BigQuery Cost Report — {data['project']} ===")
    print(f"Jobs en el periodo: {data['n_jobs']}")
    print(f"Total GB facturado: {data['total_gb']:.2f} GB")
    print(f"Coste estimado:     ${data['total_cost']:.4f} USD")
    print()

    if not df.empty:
        print(f"{'Fecha':<22} {'GB':>8} {'Coste USD':>12} {'Preview query'}")
        print("-" * 80)
        for _, row in df.iterrows():
            ts = row["creation_time"]
            if hasattr(ts, "strftime"):
                ts_str = ts.strftime("%Y-%m-%d %H:%M:%S")
            else:
                ts_str = str(ts)[:19]
            print(
                f"{ts_str:<22} {row['gb_billed']:>8.3f} "
                f"{row['cost_usd_estimate']:>12.4f}   {row.get('query_preview', '')[:60]}"
            )


def write_markdown_report(data: dict, output_path: Path) -> None:
    """Escribe el reporte en formato Markdown para docs/reports/."""
    now = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC")
    df = data["jobs"]

    lines = [
        "# GDELT BigQuery — Informe de Coste Real",
        "",
        f"**Generado:** {now}  ",
        f"**Proyecto GCP:** `{data['project']}`  ",
        f"**Jobs auditados:** {data['n_jobs']}  ",
        "",
        "## Resumen",
        "",
        f"| Métrica | Valor |",
        f"|---|---|",
        f"| Total GB facturado | **{data['total_gb']:.2f} GB** |",
        f"| Coste estimado sobre free tier | **${data['total_cost']:.4f} USD** |",
        f"| Free tier mensual | 1,000 GB |",
        f"| Jobs totales auditados | {data['n_jobs']} |",
        "",
        "## Detalle por job",
        "",
        "| Fecha (UTC) | GB Facturado | Coste USD | Query (preview) |",
        "|---|---|---|---|",
    ]

    if not df.empty:
        for _, row in df.iterrows():
            ts = row["creation_time"]
            ts_str = ts.strftime("%Y-%m-%d %H:%M:%S") if hasattr(ts, "strftime") else str(ts)[:19]
            preview = (row.get("query_preview") or "")[:80].replace("|", "\\|")
            lines.append(
                f"| {ts_str} | {row['gb_billed']:.3f} | ${row['cost_usd_estimate']:.4f} | `{preview}` |"
            )
    else:
        lines.append("| — | — | — | Sin jobs registrados en el periodo |")

    lines += [
        "",
        "## Notas",
        "",
        "- El free tier permanente de BigQuery es **1 TB/mes** por proyecto.",
        "- El coste por TB sobre el free tier es **$6.25 USD/TB**.",
        "- Las queries del pipeline diario (~500 MB/semana) están muy por debajo del free tier.",
        "- El backfill histórico 2015–2026 (~2.57 TB total) fue cubierto por el crédito de $300 del free trial.",
        "",
        "*Generado por `scripts/diagnostics/gdelt_cost_report.py`*",
    ]

    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text("\n".join(lines), encoding="utf-8")
    print(f"\nReporte guardado en: {output_path}")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Reporte de coste BigQuery para los jobs GDELT del TFG"
    )
    parser.add_argument(
        "--last-n-days", type=int, default=90,
        help="Días hacia atrás para buscar jobs (default: 90)"
    )
    parser.add_argument(
        "--last-n-jobs", type=int, default=100,
        help="Número máximo de jobs a recuperar (default: 100)"
    )
    parser.add_argument(
        "--output", type=str, default=None,
        help="Ruta del fichero Markdown de salida (opcional)"
    )
    args = parser.parse_args()

    project = os.environ.get("GOOGLE_CLOUD_PROJECT")
    if not project:
        print("ERROR: GOOGLE_CLOUD_PROJECT no configurado.")
        sys.exit(1)

    data = run_cost_report(project, args.last_n_days, args.last_n_jobs)
    print_report(data)

    if args.output:
        write_markdown_report(data, Path(args.output))


if __name__ == "__main__":
    main()
