"""
scripts/compute_degeneration_flags.py
=======================================
Computa y persiste los flags de degeneración en model_runs para todos los
slots con is_deployed=TRUE. Con --hpo-dir PATH incluye además los runs
públicos run_tag='hpo' (status='ok') cuyo model_path empiece por ese
directorio, y SOLO su generación más reciente — la comparativa HPO
informativa vive en models/hpo/ y nunca se sirve. El UPDATE nunca toca
is_deployed.

Serving-path replicado de ml_contract.predict():
  1. load_model(model_path)           — pkl exacto registrado en BD
  2. load_feature_matrix(...)         — feature_cols + nan_passthrough del metadata
  3. Imputación median_fold_aware     — si imputation_mechanism lo indica
  4. Escalado StandardScaler          — si scaler_state en metadata
  5. model.predict(X_last_252)        — últimas 252 obs disponibles

Flags seteados:
  is_degenerate = n_unique == 1         (std == 0, predicción constante)
  low_signal    = std < 0.001 AND n_unique > 1
  is_calibrated = metadata.is_calibrated (leído del pkl en la misma pasada)

Snapshot de referencia (auditoría 2026-06-10, un único reentreno manual):
  is_degenerate : 8  (lasso daily ×3, xgboost daily ×3,
                       rf_clf daily h=21, xgboost_clf monthly h=5)
  low_signal    : 5  (ridge/rf/lstm/gru daily h=1, lasso weekly h=1)
  is_calibrated : TRUE en rf_clf y xgboost_clf, FALSE en resto

REPORTE, NO ASERCIÓN (a partir del reentreno mensual automatizado):
  Los conteos de arriba son una FOTO de un momento dado, no un contrato.
  Cada reentreno mensual cambia los modelos servidos (nuevos hiperparámetros,
  a veces HPO nested trimestral) y por tanto puede cambiar legítimamente
  cuántos slots caen en cada flag — eso no es un fallo del script.
  Este script reporta los conteos actuales y su variación respecto al run
  anterior (persistida en STATE_FILE), pero nunca bloquea el UPDATE por
  ello: la decisión de si una variación es preocupante es del operador, no
  de una aserción hardcodeada. La definición de los flags en sí
  (is_degenerate = n_unique==1, low_signal = std<umbral) no cambia aquí.

Uso:
  cd $HOME/TFG/version_final
  source venv/bin/activate
  python scripts/compute_degeneration_flags.py [--dry-run]
  python scripts/compute_degeneration_flags.py --hpo-dir models/hpo
"""

from __future__ import annotations

import argparse
import logging
import os
import sys
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
)
logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Constantes
# ---------------------------------------------------------------------------

TICKER = "SPY"
DB_URL = os.getenv("DATABASE_URL", "postgresql:///market_data")
MODEL_DIR = os.getenv("MODEL_DIR", "models/")
LOW_SIGNAL_STD_THRESHOLD = 0.001
N_OBS = 252  # ventana de serving-path (últimas N filas)

# Snapshot de referencia de la auditoría 2026-06-10 — solo para el mensaje
# informativo de la primera ejecución (antes de que exista STATE_FILE). No
# es una aserción: ver cabecera del módulo.
REFERENCE_DEGENERATE = 8
REFERENCE_LOW_SIGNAL = 5

# Persiste los conteos de la última ejecución real (no --dry-run) para poder
# reportar la variación respecto al run anterior. Un JSON simple basta: solo
# lo lee/escribe este script, nunca se consulta desde la API ni otro script.
STATE_FILE = os.getenv(
    "DEGENERATION_STATE_FILE",
    os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "logs", "degeneration_flags_state.json"),
)

# ---------------------------------------------------------------------------
# Helpers de serving-path
# ---------------------------------------------------------------------------

def _apply_serving_path(
    model: Any,
    metadata: Any,
    db_url: str,
    n_obs: int = N_OBS,
) -> np.ndarray:
    """
    Replica el preprocessing de ml_contract.predict() y devuelve las
    predicciones sobre las últimas n_obs filas del feature matrix.

    Pasos: load_feature_matrix → imputación → escalado → model.predict.
    """
    from data_pipeline.ml.ml_contract import apply_scaler_state, load_feature_matrix

    # ── 1. Cargar feature matrix ────────────────────────────────────── #
    # Las columnas *_available son generadas dinámicamente por la imputación
    # (training.py:1343) y no existen en el DB. Se añaden en el paso 2.
    base_feature_cols = [
        c for c in metadata.feature_cols if not c.endswith("_available")
    ]
    X, _y, _dates = load_feature_matrix(
        db_url=db_url,
        ticker=metadata.ticker,
        granularity=metadata.granularity,
        feature_cols=base_feature_cols,
        horizon=metadata.horizon,
        quality_filter=metadata.quality_filter,
        nan_passthrough_cols=metadata.nan_passthrough_cols,
    )

    # ── 2. Imputación median_fold_aware ─────────────────────────────── #
    if metadata.imputation_mechanism == "median_fold_aware":
        X = X.copy()
        for col, median_val in metadata.imputation_constants.items():
            if col in X.columns:
                X[f"{col}_available"] = X[col].notna().astype(float)
                X[col] = X[col].fillna(median_val)

    # ── 3. Escalado StandardScaler ──────────────────────────────────── #
    X = apply_scaler_state(X, metadata.scaler_state)

    # ── 4. Últimas n_obs filas ──────────────────────────────────────── #
    X_window = X.iloc[-n_obs:]

    # ── 5. Predicción ───────────────────────────────────────────────── #
    # Para clasificadores: usar predict_proba()[:,1] (probabilidad de subida),
    # que es lo que sirve la API. predict() solo devuelve labels 0/1 y puede
    # enmascarar modelos constantes-en-probabilidad (xgboost_clf monthly h=5
    # siempre predice P=0.780 aunque predict() alterne 0/1 por umbral 0.5).
    if metadata.task_type == "classification" and hasattr(model, "predict_proba"):
        try:
            proba = model.predict_proba(X_window)
            if proba is not None and proba.ndim == 2:
                return proba[:, 1]
        except Exception:
            pass  # fallback a predict()
    return model.predict(X_window)


# ---------------------------------------------------------------------------
# Lógica de flags
# ---------------------------------------------------------------------------

def _compute_flags(
    preds: np.ndarray,
    is_calibrated_meta: bool,
    model_name: str,
) -> Tuple[bool, bool, bool]:
    """
    Devuelve (is_degenerate, low_signal, is_calibrated).

    baseline_mean es constante por diseño (predice la media histórica); no se
    marca is_degenerate. La UI lo identifica como benchmark vía model_name.
    """
    preds_flat = np.asarray(preds).ravel()
    n_unique = len(np.unique(preds_flat))
    std = float(np.std(preds_flat))
    is_degenerate = (n_unique == 1) and (model_name != "baseline_mean")
    # n_unique > 1 es explícito: baseline_mean tiene n_unique=1 y std=0 pero
    # no es degenerate ni low_signal — es benchmark. Sin esta guarda caería
    # en low_signal al excluirlo de is_degenerate.
    low_signal = (not is_degenerate) and (n_unique > 1) and (std < LOW_SIGNAL_STD_THRESHOLD)
    return is_degenerate, low_signal, is_calibrated_meta


# ---------------------------------------------------------------------------
# Estado (para reportar variación respecto al run anterior)
# ---------------------------------------------------------------------------

def _load_previous_state(state_file: str) -> Optional[Dict[str, Any]]:
    """Devuelve el estado del run anterior, o None si no existe/está corrupto."""
    import json

    if not os.path.exists(state_file):
        return None
    try:
        with open(state_file, "r", encoding="utf-8") as f:
            return json.load(f)
    except Exception as exc:
        logger.warning("No se pudo leer STATE_FILE ('%s'): %s. Se trata como primera ejecución.", state_file, exc)
        return None


def _save_state(state_file: str, n_degenerate: int, n_low_signal: int, n_calibrated: int, total: int) -> None:
    """Persiste los conteos de esta ejecución para la próxima comparación."""
    import json
    from datetime import datetime, timezone

    os.makedirs(os.path.dirname(state_file), exist_ok=True)
    payload = {
        "computed_at": datetime.now(tz=timezone.utc).isoformat(),
        "total_slots": total,
        "is_degenerate": n_degenerate,
        "low_signal": n_low_signal,
        "is_calibrated": n_calibrated,
    }
    with open(state_file, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)


# ---------------------------------------------------------------------------
# Entregable E — comparación contra baseline_mean (propuesta, migración 040
# NO aplicada — ver database/migrations/040_vs_baseline_label.sql). Este
# bloque comprueba en runtime si las columnas existen antes de escribir, así
# que es inofensivo ejecutar este script antes de aplicar esa migración: se
# calcula y loguea igual, solo se omite el UPDATE de esas dos columnas.
# ---------------------------------------------------------------------------

def _compute_vs_baseline(results: List[Dict]) -> None:
    """
    Añade 'vs_baseline_sharpe_delta' y 'beats_baseline' a cada dict de
    `results` (in-place). Ancla: oos_sharpe del baseline_mean DESPLEGADO del
    MISMO (ticker, granularity, horizon). Si no hay baseline para ese slot
    (no debería ocurrir — auditoría 2026-08: 1 por cada uno de los 8 slots),
    se usa un ancla de oos_sharpe=0 en su lugar, nunca se deja de calcular.

    baseline_mean queda excluido (ambos campos None en su propia fila) — no
    se compara consigo mismo, igual que is_degenerate/low_signal.

    Es un HECHO MEDIDO, no un veredicto: no decide nada sobre is_deployed.
    """
    baseline_sharpe_by_slot: Dict[Tuple[str, str, int], Optional[float]] = {}
    for r in results:
        if r["model_name"] == "baseline_mean":
            baseline_sharpe_by_slot[(r["ticker"], r["granularity"], r["horizon"])] = r["oos_sharpe"]

    for r in results:
        if r["model_name"] == "baseline_mean":
            r["vs_baseline_sharpe_delta"] = None
            r["beats_baseline"] = None
            continue

        key = (r["ticker"], r["granularity"], r["horizon"])
        baseline_sharpe = baseline_sharpe_by_slot.get(key)
        if baseline_sharpe is None:
            # No hay baseline_mean desplegado para este slot (o su oos_sharpe
            # es NULL). El comportamiento no cambia — se sigue calculando el
            # delta — pero contra 0.0 en vez de contra un benchmark real, así
            # que dejamos constancia en el log en vez de hacerlo en silencio.
            logger.warning(
                "vs_baseline: sin baseline_mean para %s/%s/h=%s — delta calculado contra ancla 0.0",
                r["ticker"], r["granularity"], r["horizon"],
            )
            baseline_sharpe = 0.0  # ancla de respaldo si falta el benchmark del slot

        if r["oos_sharpe"] is None:
            r["vs_baseline_sharpe_delta"] = None
            r["beats_baseline"] = None
        else:
            delta = r["oos_sharpe"] - baseline_sharpe
            r["vs_baseline_sharpe_delta"] = delta
            r["beats_baseline"] = delta > 0


def _vs_baseline_columns_exist(engine) -> bool:
    from sqlalchemy import text

    with engine.connect() as conn:
        n = conn.execute(
            text(
                "SELECT count(*) FROM information_schema.columns "
                "WHERE table_name = 'model_runs' "
                "  AND column_name IN ('vs_baseline_sharpe_delta', 'beats_baseline')"
            )
        ).scalar_one()
    return n == 2


def _format_delta(current: int, previous: Optional[int]) -> str:
    if previous is None:
        return f"{current} (sin run anterior para comparar)"
    delta = current - previous
    sign = "+" if delta > 0 else ""
    return f"{current} (anterior: {previous}, Δ{sign}{delta})"


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main() -> None:
    parser = argparse.ArgumentParser(
        description="Computa y persiste is_degenerate, low_signal, is_calibrated "
                    "en model_runs para todos los slots con is_deployed=TRUE."
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Muestra los flags sin hacer UPDATE en la BD.",
    )
    parser.add_argument(
        "--hpo-dir",
        metavar="PATH",
        default=None,
        help=(
            "Directorio de los .pkl de la pasada HPO informativa "
            "(p.ej. models/hpo). Si se pasa, además de los slots desplegados "
            "se flaggean los runs públicos run_tag='hpo', status='ok' cuyo "
            "model_path empiece por ese directorio, y SOLO la generación "
            "entrenada más recientemente (la retención en disco conserva "
            "más de una). Sin este flag, comportamiento idéntico al "
            "histórico: solo is_deployed=TRUE."
        ),
    )
    args = parser.parse_args()
    dry_run: bool = args.dry_run
    hpo_dir: Optional[str] = args.hpo_dir

    from sqlalchemy import create_engine, text
    from data_pipeline.ml.serialization import load_model

    engine = create_engine(DB_URL)

    # ── Consulta de slots desplegados ───────────────────────────────── #
    with engine.connect() as conn:
        rows = list(conn.execute(
            text(
                """
                SELECT id, ticker, model_name, granularity, horizon, run_tag, model_path, oos_sharpe
                FROM model_runs
                WHERE is_deployed = TRUE
                ORDER BY granularity, horizon, model_name
                """
            )
        ).fetchall())

    n_deployed = len(rows)
    logger.info("Slots con is_deployed=TRUE: %d", n_deployed)
    if n_deployed == 0:
        logger.error("No hay runs desplegados. Ejecuta primero el UPDATE is_deployed.")
        sys.exit(1)

    # ── Consulta opcional de la pasada HPO informativa (--hpo-dir) ───── #
    # Solo la generación MÁS RECIENTE (trained_at::date == el máximo del
    # propio conjunto hpo): la retención en disco conserva varias generaciones
    # de .pkl (RETRAIN_RETENTION_KEEP_N, por defecto 2) y no queremos
    # reflaggear la vieja. Con el scope que usa monthly_retrain
    # (HPO_SCOPES['no-networks'] en retrain_all_production_models.py: ridge,
    # lasso, random_forest, random_forest_clf, xgboost, xgboost_clf) son
    # 6 modelos × 3 horizontes daily (1, 5, 21) = 18 filas.
    n_hpo = 0
    if hpo_dir:
        hpo_prefix = os.path.join(hpo_dir, "")  # asegura separador final
        with engine.connect() as conn:
            hpo_rows = list(conn.execute(
                text(
                    """
                    SELECT id, ticker, model_name, granularity, horizon, run_tag, model_path, oos_sharpe
                    FROM model_runs
                    WHERE owner_user_id IS NULL
                      AND run_tag = 'hpo'
                      AND status = 'ok'
                      AND model_path LIKE :prefix || '%'
                      AND trained_at::date = (
                          SELECT max(trained_at::date)
                          FROM model_runs
                          WHERE owner_user_id IS NULL
                            AND run_tag = 'hpo'
                            AND status = 'ok'
                            AND model_path LIKE :prefix || '%'
                      )
                    ORDER BY granularity, horizon, model_name
                    """
                ),
                {"prefix": hpo_prefix},
            ).fetchall())

        deployed_ids = {r.id for r in rows}
        hpo_rows = [r for r in hpo_rows if r.id not in deployed_ids]
        n_hpo = len(hpo_rows)
        rows = rows + hpo_rows
        logger.info(
            "Runs HPO (--hpo-dir=%s, run_tag='hpo', última generación): %d",
            hpo_dir, n_hpo,
        )

    total = len(rows)

    # ── Procesar cada slot ──────────────────────────────────────────── #
    results: List[Dict] = []
    errors: List[str] = []

    for i, row in enumerate(rows, 1):
        run_id, ticker, model_name, granularity, horizon, run_tag, model_path, oos_sharpe = (
            row.id, row.ticker, row.model_name, row.granularity,
            row.horizon, row.run_tag, row.model_path, row.oos_sharpe,
        )
        slot_key = f"{model_name}/{granularity}/h={horizon}({run_tag})"

        # B4: un .pkl ausente en disco NO aborta la pasada — se salta con un
        # warning y se sigue. Al mezclar el conjunto desplegado con el de HPO
        # (retención, generaciones antiguas ya borradas) esto puede pasar sin
        # que signifique un fallo real.
        if not model_path or not os.path.exists(model_path):
            logger.warning("[%d/%d] SKIP (pkl no existe en disco): %s -> %s", i, total, slot_key, model_path)
            continue

        try:
            # Carga el pkl exacto del slot desplegado
            model, metadata = load_model(model_path)

            # Serving-path
            preds = _apply_serving_path(model, metadata, DB_URL)
            preds_flat = np.asarray(preds).ravel()
            n_unique = len(np.unique(preds_flat))
            std = float(np.std(preds_flat))

            is_degenerate, low_signal, is_calibrated = _compute_flags(
                preds_flat, metadata.is_calibrated, model_name
            )

            status = (
                "DEGENERATE" if is_degenerate
                else "LOW_SIGNAL" if low_signal
                else "ok"
            )
            logger.info(
                "[%d/%d] %-55s n_unique=%-4d std=%.6f  %s  cal=%s",
                i, total, slot_key, n_unique, std, status, is_calibrated,
            )

            results.append(
                {
                    "id": run_id,
                    "ticker": ticker,
                    "model_name": model_name,
                    "granularity": granularity,
                    "horizon": horizon,
                    "oos_sharpe": float(oos_sharpe) if oos_sharpe is not None else None,
                    "slot": slot_key,
                    "is_degenerate": is_degenerate,
                    "low_signal": low_signal,
                    "is_calibrated": is_calibrated,
                    "n_unique": n_unique,
                    "std": std,
                }
            )

        except Exception as exc:
            logger.error("[%d/%d] ERROR en %s: %s", i, total, slot_key, exc)
            errors.append(f"{slot_key}: {exc}")

    if errors:
        logger.error("%d slots fallaron:", len(errors))
        for e in errors:
            logger.error("  %s", e)
        sys.exit(1)

    # ── Entregable E: hecho medido vs. baseline_mean (in-place en results) ── #
    _compute_vs_baseline(results)
    vs_baseline_columns_exist = _vs_baseline_columns_exist(engine)
    n_beats = sum(1 for r in results if r["beats_baseline"] is True)
    n_labeled = sum(1 for r in results if r["beats_baseline"] is not None)
    logger.info(
        "  vs_baseline   : %d/%d modelos (no-baseline) baten a baseline_mean%s",
        n_beats, n_labeled,
        "" if vs_baseline_columns_exist else " [migración 040 no aplicada — no se persiste]",
    )
    for r in results:
        if r["model_name"] != "baseline_mean" and r["vs_baseline_sharpe_delta"] is not None:
            logger.info(
                "  [VS_BASELINE] %-55s delta=%+.4f  beats=%s",
                r["slot"], r["vs_baseline_sharpe_delta"], r["beats_baseline"],
            )

    # ── Reporte de conteos (informativo — NO bloquea el UPDATE) ────────── #
    # Los conteos cambian legítimamente de un reentreno a otro (nuevos
    # hiperparámetros, HPO trimestral); no hay un valor "correcto" fijo que
    # asertar. Se reporta el delta contra el run anterior para que el
    # operador lo revise, pero la decisión de actuar es suya.
    n_degenerate = sum(r["is_degenerate"] for r in results)
    n_low_signal = sum(r["low_signal"] for r in results)
    n_calibrated = sum(r["is_calibrated"] for r in results)

    previous = _load_previous_state(STATE_FILE)
    prev_degenerate = previous.get("is_degenerate") if previous else None
    prev_low_signal = previous.get("low_signal") if previous else None
    prev_calibrated = previous.get("is_calibrated") if previous else None

    logger.info("=" * 70)
    logger.info("RESUMEN:")
    logger.info("  is_degenerate : %s", _format_delta(n_degenerate, prev_degenerate))
    logger.info("  low_signal    : %s", _format_delta(n_low_signal, prev_low_signal))
    logger.info("  is_calibrated : %s", _format_delta(n_calibrated, prev_calibrated))
    if previous is None:
        logger.info(
            "  (snapshot de referencia de la auditoría 2026-06-10: "
            "is_degenerate=%d, low_signal=%d — sin STATE_FILE previo, "
            "informativo únicamente)",
            REFERENCE_DEGENERATE, REFERENCE_LOW_SIGNAL,
        )
    logger.info("=" * 70)

    # Slots degenerados y low_signal para auditoría
    for r in results:
        if r["is_degenerate"]:
            logger.info("  [DEGENERATE] %s", r["slot"])
    for r in results:
        if r["low_signal"]:
            logger.info("  [LOW_SIGNAL] %s", r["slot"])

    if dry_run:
        logger.info("DRY-RUN: no se modifica la BD ni STATE_FILE.")
        return

    # ── UPDATE en BD ────────────────────────────────────────────────── #
    # vs_baseline_sharpe_delta/beats_baseline solo se incluyen si la
    # migración 040 (propuesta, no aplicada) ya está en el esquema.
    if vs_baseline_columns_exist:
        update_sql = text(
            """
            UPDATE model_runs
            SET
                is_degenerate = :is_degenerate,
                low_signal    = :low_signal,
                is_calibrated = :is_calibrated,
                vs_baseline_sharpe_delta = :vs_baseline_sharpe_delta,
                beats_baseline = :beats_baseline
            WHERE id = :id
            """
        )
    else:
        update_sql = text(
            """
            UPDATE model_runs
            SET
                is_degenerate = :is_degenerate,
                low_signal    = :low_signal,
                is_calibrated = :is_calibrated
            WHERE id = :id
            """
        )
    with engine.begin() as conn:
        for r in results:
            params = {
                "id": r["id"],
                "is_degenerate": r["is_degenerate"],
                "low_signal": r["low_signal"],
                "is_calibrated": r["is_calibrated"],
            }
            if vs_baseline_columns_exist:
                params["vs_baseline_sharpe_delta"] = r["vs_baseline_sharpe_delta"]
                params["beats_baseline"] = r["beats_baseline"]
            conn.execute(update_sql, params)

    logger.info("UPDATE aplicado a %d filas.", len(results))
    engine.dispose()

    # ── Verificación post-UPDATE ────────────────────────────────────── #
    engine2 = create_engine(DB_URL)
    with engine2.connect() as conn:
        post = conn.execute(
            text(
                """
                SELECT
                    SUM(CASE WHEN is_degenerate THEN 1 ELSE 0 END) AS n_degen,
                    SUM(CASE WHEN low_signal    THEN 1 ELSE 0 END) AS n_low,
                    SUM(CASE WHEN is_calibrated THEN 1 ELSE 0 END) AS n_cal
                FROM model_runs
                WHERE is_deployed = TRUE
                """
            )
        ).fetchone()
    engine2.dispose()

    logger.info(
        "POST-UPDATE BD: is_degenerate=%d, low_signal=%d, is_calibrated=%d",
        post.n_degen, post.n_low, post.n_cal,
    )

    # Persistir el estado de ESTE run para que la próxima ejecución pueda
    # reportar la variación (post-UPDATE: son los conteos que quedan en BD).
    _save_state(STATE_FILE, post.n_degen, post.n_low, post.n_cal, total=len(results))
    logger.info("Estado guardado en '%s' para la próxima comparación.", STATE_FILE)


if __name__ == "__main__":
    main()
