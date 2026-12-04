"""
scripts/backfill_public_artifacts.py
=====================================
Backfill de model_artifacts (migración 034) para los model_runs públicos
"servibles" — los que /modelos ofrece como modelo predecible (excluye el
benchmark baseline_mean, que la UI solo usa como fila de referencia B&H,
ver frontend ModelDeck.tsx FAMILY_ORDER.filter(name !== "baseline_mean")).

Sin este backfill, /predictions/model devuelve 404 en esos model_runs
públicos preexistentes (anteriores a la migración 034, que solo empezó a
poblar model_artifacts para runs nuevos vía store_model_artifact()).

Criterio "servible" (idéntico al WHERE de GET /api/v1/models/performance
en api/routers/models.py, menos el filtro de baseline_mean que aplica el
frontend):

    is_deployed = TRUE AND status = 'ok' AND model_name <> 'baseline_mean'

Confirmado en recon (2026-07): 72 model_runs, todos con owner_user_id IS
NULL, todos con .pkl presente en disco, ~20MB en total.

Idempotente: si el model_run ya tiene fila en model_artifacts, se salta
(no se re-lee ni re-escribe el .pkl). Relanzable sin duplicar ni petar.

Uso:
  cd ~/TFG/version_final
  source venv/bin/activate
  export DATABASE_URL=postgresql:///market_data

  python scripts/backfill_public_artifacts.py --dry-run
  python scripts/backfill_public_artifacts.py
"""

from __future__ import annotations

import argparse
import logging
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
)
logger = logging.getLogger(__name__)

DB_URL = os.getenv("DATABASE_URL", "postgresql:///market_data")

SERVIBLE_QUERY = """
    SELECT mr.id, mr.model_name, mr.granularity, mr.horizon, mr.model_path
    FROM model_runs mr
    LEFT JOIN model_artifacts ma ON ma.model_run_id = mr.id
    WHERE mr.is_deployed = TRUE
      AND mr.status = 'ok'
      AND mr.model_name <> 'baseline_mean'
      AND ma.model_run_id IS NULL
    ORDER BY mr.id
"""


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Backfill de model_artifacts para model_runs públicos servibles."
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Reporta qué haría sin escribir en la BD.",
    )
    args = parser.parse_args()
    dry_run: bool = args.dry_run

    from sqlalchemy import create_engine, text
    from data_pipeline.ml.serialization import store_model_artifact

    engine = create_engine(DB_URL)

    with engine.connect() as conn:
        pending = conn.execute(text(SERVIBLE_QUERY)).mappings().all()
        already = conn.execute(
            text(
                """
                SELECT count(*) AS n
                FROM model_runs mr
                JOIN model_artifacts ma ON ma.model_run_id = mr.id
                WHERE mr.is_deployed = TRUE
                  AND mr.status = 'ok'
                  AND mr.model_name <> 'baseline_mean'
                """
            )
        ).scalar_one()

    logger.info("Servibles con artifact ya presente (skip): %d", already)
    logger.info("Servibles pendientes de backfill: %d", len(pending))

    inserted = 0
    failed: list[str] = []
    total_bytes = 0

    for row in pending:
        slot_key = f"id={row['id']} {row['model_name']}/{row['granularity']}/h={row['horizon']}"
        model_path = row["model_path"]

        if not model_path or not os.path.exists(model_path):
            msg = f"{slot_key}: model_path no encontrado en disco ('{model_path}')"
            logger.error(msg)
            failed.append(msg)
            continue

        if dry_run:
            size = os.path.getsize(model_path)
            logger.info("[DRY-RUN] insertaría %s (%d bytes, %s)", slot_key, size, model_path)
            inserted += 1
            total_bytes += size
            continue

        try:
            size = store_model_artifact(DB_URL, row["id"], model_path)
            inserted += 1
            total_bytes += size
            logger.info("Insertado %s (%d bytes)", slot_key, size)
        except Exception as exc:
            msg = f"{slot_key}: {type(exc).__name__}: {exc}"
            logger.error("FALLO %s", msg)
            failed.append(msg)

    engine.dispose()

    logger.info("=" * 70)
    logger.info("RESUMEN (%s)", "DRY-RUN" if dry_run else "LIVE")
    logger.info("  Insertados : %d", inserted)
    logger.info("  Ya existían (skip) : %d", already)
    logger.info("  Fallidos   : %d", len(failed))
    logger.info("  Bytes totales insertados: %d (%.2f MB)", total_bytes, total_bytes / 1e6)
    if failed:
        logger.info("  Detalle de fallos:")
        for f in failed:
            logger.info("    - %s", f)
    logger.info("=" * 70)

    if failed:
        sys.exit(1)


if __name__ == "__main__":
    main()
