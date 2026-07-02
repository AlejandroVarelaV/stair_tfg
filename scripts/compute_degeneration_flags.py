"""
scripts/compute_degeneration_flags.py
=======================================
Computa y persiste los flags de degeneración en model_runs para todos los
slots con is_deployed=TRUE.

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

Resultados esperados (auditoría 2026-06-10):
  is_degenerate : 8  (lasso daily ×3, xgboost daily ×3,
                       rf_clf daily h=21, xgboost_clf monthly h=5)
  low_signal    : 5  (ridge/rf/lstm/gru daily h=1, lasso weekly h=1)
  is_calibrated : TRUE en rf_clf y xgboost_clf, FALSE en resto

Si los conteos difieren, el script termina con código de salida 1 y reporte.

Uso:
  cd /home/stair/TFG/version_final
  source venv/bin/activate
  python scripts/compute_degeneration_flags.py [--dry-run]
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

EXPECTED_DEGENERATE = 8
EXPECTED_LOW_SIGNAL = 5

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
    from data_pipeline.ml.ml_contract import load_feature_matrix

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
    scaler_state: Optional[Dict[str, Any]] = metadata.scaler_state
    if scaler_state is not None:
        from sklearn.preprocessing import StandardScaler as _SS
        inf_scaler = _SS()
        inf_scaler.mean_ = np.array(scaler_state["mean_"])
        inf_scaler.scale_ = np.array(scaler_state["scale_"])
        inf_scaler.n_features_in_ = len(scaler_state["mean_"])
        cols_to_scale = [
            c for c in scaler_state.get("feature_names", []) if c in X.columns
        ]
        if cols_to_scale:
            X = X.copy()
            X[cols_to_scale] = inf_scaler.transform(
                X[cols_to_scale].values.astype(float)
            )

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
    args = parser.parse_args()
    dry_run: bool = args.dry_run

    from sqlalchemy import create_engine, text
    from data_pipeline.ml.serialization import load_model

    engine = create_engine(DB_URL)

    # ── Consulta de slots desplegados ───────────────────────────────── #
    with engine.connect() as conn:
        rows = conn.execute(
            text(
                """
                SELECT id, model_name, granularity, horizon, run_tag, model_path
                FROM model_runs
                WHERE is_deployed = TRUE
                ORDER BY granularity, horizon, model_name
                """
            )
        ).fetchall()

    total = len(rows)
    logger.info("Slots con is_deployed=TRUE: %d", total)
    if total == 0:
        logger.error("No hay runs desplegados. Ejecuta primero el UPDATE is_deployed.")
        sys.exit(1)

    # ── Procesar cada slot ──────────────────────────────────────────── #
    results: List[Dict] = []
    errors: List[str] = []

    for i, row in enumerate(rows, 1):
        run_id, model_name, granularity, horizon, run_tag, model_path = (
            row.id, row.model_name, row.granularity,
            row.horizon, row.run_tag, row.model_path,
        )
        slot_key = f"{model_name}/{granularity}/h={horizon}({run_tag})"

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

    # ── Verificación de conteos ─────────────────────────────────────── #
    n_degenerate = sum(r["is_degenerate"] for r in results)
    n_low_signal = sum(r["low_signal"] for r in results)
    n_calibrated = sum(r["is_calibrated"] for r in results)

    logger.info("=" * 70)
    logger.info("RESUMEN:")
    logger.info("  is_degenerate : %d  (esperado %d)", n_degenerate, EXPECTED_DEGENERATE)
    logger.info("  low_signal    : %d  (esperado %d)", n_low_signal, EXPECTED_LOW_SIGNAL)
    logger.info("  is_calibrated : %d", n_calibrated)
    logger.info("=" * 70)

    # Slots degenerados y low_signal para auditoría
    for r in results:
        if r["is_degenerate"]:
            logger.info("  [DEGENERATE] %s", r["slot"])
    for r in results:
        if r["low_signal"]:
            logger.info("  [LOW_SIGNAL] %s", r["slot"])

    mismatch = (
        n_degenerate != EXPECTED_DEGENERATE
        or n_low_signal != EXPECTED_LOW_SIGNAL
    )
    if mismatch:
        logger.error(
            "CONTEOS NO COINCIDEN CON AUDITORÍA. "
            "Esperado: is_degenerate=%d, low_signal=%d. "
            "Obtenido: is_degenerate=%d, low_signal=%d. "
            "NO se aplica el UPDATE. Revisar el mapa de flags.",
            EXPECTED_DEGENERATE, EXPECTED_LOW_SIGNAL,
            n_degenerate, n_low_signal,
        )
        sys.exit(1)

    logger.info("Conteos validados. Esperado == Obtenido.")

    if dry_run:
        logger.info("DRY-RUN: no se modifica la BD.")
        return

    # ── UPDATE en BD ────────────────────────────────────────────────── #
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
            conn.execute(
                update_sql,
                {
                    "id": r["id"],
                    "is_degenerate": r["is_degenerate"],
                    "low_signal": r["low_signal"],
                    "is_calibrated": r["is_calibrated"],
                },
            )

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


if __name__ == "__main__":
    main()
