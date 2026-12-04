"""
scripts/retrain_all_production_models.py
==========================================
Reentrena toda la suite de modelos de producción con:
  - Tres fuentes de sentimiento (AV + Finnhub + GDELT)
  - Modelo de costes de transacción (integrado en el backtest)
  - Hiperparámetros calculados desde cero en cada reentreno: HPO NESTED
    dentro del walk-forward (--use-optuna — cada fold optimiza y evalúa con
    su propio split, nunca se reutilizan best_hyperparams guardados de un
    estudio Optuna anterior) o defaults/mini-grid del modelo (--no-optuna,
    modo por defecto). Cero leakage en ambos modos.

IDEMPOTENTE:
  Si ya existe un .pkl entrenado HOY para un combo dado, se salta.
  Relanzar el script no duplica modelos del mismo día.

RESUMIBLE:
  Si el script se interrumpe a mitad, relanzarlo continúa desde donde quedó
  (gracias a la verificación de pkl existente por fecha).

MODOS DE EJECUCIÓN:
  # Pasada rápida (default): solo defaults, ~15 min para 30 modelos daily
  python scripts/retrain_all_production_models.py --no-optuna

  # HPO nested solo en árboles+lineales (sin redes — ver --hpo-scope):
  python scripts/retrain_all_production_models.py --use-optuna --hpo-scope no-networks

  # Granularidad específica:
  python scripts/retrain_all_production_models.py --no-optuna --granularity daily

  # Skip modelos lentos (LSTM, GRU):
  python scripts/retrain_all_production_models.py --no-optuna --skip-lstm

REGISTRO:
  Cada retraining se registra en public.retraining_audit (migración 021)
  con: git_commit, hyperparams, métricas OOS, ruta del pkl.

USO:
  cd $HOME/TFG/version_final
  source venv/bin/activate
  DATABASE_URL=postgresql://... python scripts/retrain_all_production_models.py --no-optuna
"""

from __future__ import annotations

import argparse
import logging
import os
import subprocess
import sys
import time
from datetime import date, datetime, timezone
from typing import Any, Dict, List, Optional, Tuple

import json

# Añadir el directorio raíz al path
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
)
logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Constantes de producción
# ---------------------------------------------------------------------------

TICKER = "SPY"
MODEL_DIR = os.getenv("MODEL_DIR", "models/")
DB_URL = os.getenv(
    "DATABASE_URL",
    "postgresql://user:pass@localhost:5432/sp500",
)

# Combinaciones de producción para granularity=daily (foco principal)
DAILY_MODELS = [
    "baseline_mean", "ridge", "lasso",
    "random_forest", "xgboost",
    "lstm", "gru",
    "random_forest_clf", "xgboost_clf", "stacking_clf",
]

TREE_MODELS = {"xgboost", "xgboost_clf", "random_forest", "random_forest_clf"}
SEQUENCE_MODELS = {"lstm", "gru"}
# Modelos que pueden recibir HPO nested en granularity=daily.
# Baseline y stacking van siempre en run default (configs fijas).
HPO_MODELS = TREE_MODELS | {"ridge", "lasso"} | SEQUENCE_MODELS

# Alcance del HPO (--hpo-scope). Medición en Hetzner CX23 (2 vCPU, HPO nested
# real): 12 combos daily de árboles = 248 min (random_forest_clf 145,
# random_forest 93, xgboost 5.4, xgboost_clf 3.9); los 6 combos daily de
# redes (lstm+gru) = 503 min — más que los árboles solos, porque Optuna elige
# lookback=29 para gru en vez del 5 por defecto. Decisión: las redes quedan
# FUERA del HPO, siempre van con defaults (siguen calculándose desde cero
# cada reentreno — cero leakage, solo que sin búsqueda de hiperparámetros).
# 'no-networks' es el scope que usa el reentreno mensual: scripts/
# monthly_retrain.py lo lanza cada mes como pasada informativa (run_tag='hpo',
# MODEL_DIR=models/hpo/) que NO se sirve — la web sirve siempre la variante
# 'default'. El HPO ya no es trimestral.
HPO_SCOPES: Dict[str, frozenset] = {
    "all": frozenset(HPO_MODELS),
    "no-networks": frozenset(HPO_MODELS - SEQUENCE_MODELS),
    "trees": frozenset(TREE_MODELS),
}

HORIZONS: List[int] = [1, 5, 21]
GRANULARITIES: List[str] = ["daily", "weekly", "monthly"]


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _get_git_commit() -> str:
    """Devuelve el hash corto del HEAD actual."""
    try:
        return subprocess.check_output(
            ["git", "rev-parse", "--short", "HEAD"],
            stderr=subprocess.DEVNULL,
        ).decode().strip()
    except Exception:
        return "unknown"


def _model_already_retrained_today(
    model_name: str,
    granularity: str,
    horizon: int,
    model_dir: str,
    run_tag: Optional[str] = None,
) -> bool:
    """
    Comprueba si existe un .pkl del modelo entrenado HOY con el mismo run_tag.

    Con run_tag: busca {TICKER}_{gran}_{h}d_{model}_{run_tag}_{YYYYMMDD}*.pkl
    Sin run_tag: busca {TICKER}_{gran}_{h}d_{model}_{YYYYMMDD}*.pkl

    El run_tag en el prefijo garantiza que runs 'hpo' y 'default' del mismo día
    no se bloqueen mutuamente (cada run tiene su propio prefijo único).
    """
    today = date.today().strftime("%Y%m%d")
    if run_tag:
        prefix = f"{TICKER}_{granularity}_{horizon}d_{model_name}_{run_tag}_{today}"
    else:
        prefix = f"{TICKER}_{granularity}_{horizon}d_{model_name}_{today}"
    try:
        for fname in os.listdir(model_dir):
            if fname.startswith(prefix) and fname.endswith(".pkl"):
                return True
    except FileNotFoundError:
        pass
    return False


def _get_optuna_best_params(
    model_name: str,
    granularity: str,
    horizon: int,
    task_type: str,
) -> Optional[Dict[str, Any]]:
    """
    DEPRECATED — No usar para producción (OPT-01: estudios contaminados).

    Los estudios Optuna en PostgreSQL (Flujo B) se generaron pasando el dataset
    completo a los objetivos, lo que produce hiperparámetros que han visto los
    datos de test del walk-forward externo. Usarlos inflacionaría las métricas OOS.

    Flujo correcto para producción: pasar use_hpo=True a train_and_evaluate(),
    que ejecuta HPO nested dentro de cada fold (Flujo A corregido).

    Esta función se mantiene para referencia histórica y exploración interactiva
    (Flujo B = exploración, no producción). No la uses en retrain_combo.
    """
    logger.warning(
        "DEPRECATED _get_optuna_best_params: los estudios Optuna en PostgreSQL "
        "fueron generados con OPT-01 (leakage temporal). "
        "No usar para evaluación de producción. "
        "Usa use_hpo=True en train_and_evaluate() para nested HPO correcto."
    )
    try:
        from data_pipeline.ml.optuna_studies import get_best_params_from_study
        return get_best_params_from_study(
            model_name=model_name,
            granularity=granularity,
            horizon=horizon,
            task_type=task_type,
            db_url=DB_URL,
        )
    except Exception as exc:
        logger.debug("No se pudo recuperar params Optuna para %s: %s", model_name, exc)
        return None


def _register_audit(
    model_name: str,
    granularity: str,
    horizon: int,
    task_type: str,
    hyperparams: Optional[dict],
    metrics_oos: Optional[dict],
    optuna_study: Optional[str],
    model_pkl_path: str,
    git_commit: str,
    notes: str = "",
) -> None:
    """Inserta una fila en retraining_audit. Best-effort: no propaga errores."""
    try:
        from sqlalchemy import create_engine, text
        sql = text(
            """
            INSERT INTO retraining_audit
                (model_name, granularity, horizon, task_type,
                 hyperparams, metrics_oos, optuna_study,
                 model_pkl_path, git_commit, notes)
            VALUES
                (:model_name, :granularity, :horizon, :task_type,
                 CAST(:hyperparams AS JSONB), CAST(:metrics_oos AS JSONB),
                 :optuna_study, :model_pkl_path, :git_commit, :notes)
            """
        )
        engine = create_engine(DB_URL)
        with engine.begin() as conn:
            conn.execute(sql, {
                "model_name":     model_name,
                "granularity":    granularity,
                "horizon":        horizon,
                "task_type":      task_type,
                "hyperparams":    json.dumps(hyperparams) if hyperparams else None,
                "metrics_oos":    json.dumps(metrics_oos) if metrics_oos else None,
                "optuna_study":   optuna_study,
                "model_pkl_path": model_pkl_path,
                "git_commit":     git_commit,
                "notes":          notes,
            })
        engine.dispose()
    except Exception as exc:
        logger.warning("No se pudo registrar en retraining_audit: %s", exc)


# ---------------------------------------------------------------------------
# Función principal de retraining
# ---------------------------------------------------------------------------

def retrain_combo(
    model_name: str,
    granularity: str,
    horizon: int,
    use_optuna: bool,
    git_commit: str,
    dry_run: bool = False,
    run_tag: Optional[str] = None,
) -> Tuple[bool, str]:
    """
    Entrena un combo (model_name, granularity, horizon) y lo registra.

    Returns
    -------
    (success: bool, message: str)
    """
    from data_pipeline.ml.models.registry import get_model, MODEL_REGISTRY
    from data_pipeline.ml.ml_contract import (  # noqa: PLC0415
        FEATURE_COLS_BY_MODEL,
        NAN_PASSTHROUGH_COLS_BY_MODEL,
        IMPUTATION_MECHANISM_BY_MODEL,
    )

    if model_name not in MODEL_REGISTRY:
        return False, f"Modelo '{model_name}' no en MODEL_REGISTRY"

    model = get_model(model_name)
    task_type = model.task_type

    # Determinar modo HPO
    # use_optuna=True activa HPO nested (Flujo A corregido, OPT-01 solucionado).
    # HPO solo en daily y para HPO_MODELS; weekly/monthly siempre default.
    optuna_study_name: Optional[str] = None
    hyperparams: Optional[dict] = None
    use_nested_hpo = use_optuna and model_name in HPO_MODELS and granularity == "daily"

    hpo_n_trials = 20 if model_name in SEQUENCE_MODELS else 50

    if use_nested_hpo:
        optuna_study_name = f"{model_name}_{granularity}_{horizon}d_{task_type}_nested"
        logger.info(
            "  [Optuna] Nested HPO activado para %s (dentro del walk-forward, n_trials=%d).",
            model_name, hpo_n_trials,
        )

    if dry_run:
        logger.info("  [DRY-RUN] Omitiría el entrenamiento real.")
        return True, "dry-run"

    # Entrenar
    from data_pipeline.ml.training import train_and_evaluate, _register_model_run, _save_shap_importance, _save_period_metrics, insert_permutation_importance

    t0 = time.monotonic()
    try:
        result = train_and_evaluate(
            model=model,
            db_url=DB_URL,
            ticker=TICKER,
            granularity=granularity,
            horizon=horizon,
            feature_cols=FEATURE_COLS_BY_MODEL.get(model_name),
            nan_passthrough_cols=NAN_PASSTHROUGH_COLS_BY_MODEL.get(model_name, []),
            imputation_mechanism=IMPUTATION_MECHANISM_BY_MODEL.get(model_name, "none"),
            serialize=True,
            model_dir=MODEL_DIR,
            use_hpo=use_nested_hpo,
            hpo_n_trials=hpo_n_trials,
            run_tag=run_tag,
        )
    except Exception as exc:
        return False, f"{type(exc).__name__}: {exc}"

    elapsed = round(time.monotonic() - t0, 1)

    # Registrar en model_runs + SHAP + period metrics
    run_id = _register_model_run(db_url=DB_URL, result=result, status="ok")
    _save_shap_importance(
        db_url=DB_URL, model_run_id=run_id,
        ticker=TICKER, model_name=model_name,
        task_type=task_type, fold_shap_data=result.fold_shap_data,
    )
    if result.permutation_importance_data:
        insert_permutation_importance(
            db_url=DB_URL, model_run_id=run_id,
            ticker=TICKER, model_name=model_name,
            task_type=task_type,
            importances=result.permutation_importance_data,
            fold_index=max(result.n_folds_completed - 1, 0),
        )
    _save_period_metrics(
        db_url=DB_URL, model_run_id=run_id,
        model_name=model_name, ticker=TICKER,
        period_metrics=result.period_metrics,
    )

    # Registrar en retraining_audit
    _register_audit(
        model_name=model_name,
        granularity=granularity,
        horizon=horizon,
        task_type=task_type,
        hyperparams=hyperparams or result.best_hyperparams,
        metrics_oos=result.oos_metrics,
        optuna_study=optuna_study_name,
        model_pkl_path=result.model_path,
        git_commit=git_commit,
        notes=f"retrain_all --{'use-optuna' if use_optuna else 'no-optuna'} --run-tag={run_tag}, {elapsed}s",
    )

    msg = (
        f"dir_acc={result.directional_acc:.4f}, "
        f"folds={result.n_folds_completed}, "
        f"t={elapsed}s, path={result.model_path}"
    )
    return True, msg


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Reentrena todos los modelos de producción del S&P500 Analyst.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__,
    )
    mode = p.add_mutually_exclusive_group(required=True)
    mode.add_argument(
        "--no-optuna",
        action="store_true",
        help="Usar hiperparámetros por defecto. Rápido (~15 min daily).",
    )
    mode.add_argument(
        "--use-optuna",
        action="store_true",
        help="HPO nested dentro del walk-forward: cada fold optimiza y evalúa "
             "con su propio split. NUNCA reutiliza best_hyperparams guardados "
             "de un estudio Optuna anterior (eso sería leakage) — requiere "
             "--hpo-scope para decidir qué modelos entran en la búsqueda.",
    )
    p.add_argument(
        "--granularity",
        choices=["daily", "weekly", "monthly", "all"],
        default="daily",
        help="Granularidad a reentrenar. Default: daily.",
    )
    p.add_argument(
        "--skip-lstm",
        action="store_true",
        help="Omitir LSTM y GRU (lentos en CPU).",
    )
    p.add_argument(
        "--optuna-only-trees",
        action="store_true",
        help="Con --use-optuna, solo reentrenar modelos arbóreos.",
    )
    p.add_argument(
        "--optuna-only-networks",
        action="store_true",
        help="Con --use-optuna, solo reentrenar redes (lstm, gru).",
    )
    p.add_argument(
        "--run-tag",
        choices=["hpo", "default"],
        default=None,
        help="Etiqueta del run: 'hpo' o 'default'. "
             "Aparece en el nombre del pkl y en model_runs.run_tag.",
    )
    p.add_argument(
        "--dry-run",
        action="store_true",
        help="Listar combos sin entrenar realmente.",
    )
    p.add_argument(
        "--hpo-scope",
        choices=["all", "no-networks", "trees"],
        default=None,
        help="Único sitio donde vive el reparto HPO/defaults — la misma "
             "bandera decide qué entrena cada pasada, según el modo:\n"
             "  Con --use-optuna: qué modelos de HPO_MODELS reciben HPO "
             "nested en daily (OBLIGATORIO con --use-optuna, sin default "
             "silencioso).\n"
             "  Con --no-optuna: qué modelos omitir en daily porque ya los "
             "cubrió una pasada --use-optuna previa del MISMO scope, en el "
             "MISMO mes (opcional; sin especificar, no se omite nada). No "
             "afecta weekly/monthly, donde nunca hay HPO.\n"
             "'all' = HPO_MODELS completo (árboles+lineales+redes). "
             "'no-networks' = árboles+lineales, sin lstm/gru (ver comentario "
             "de HPO_SCOPES: redes tardan casi el doble en HPO que los "
             "árboles — 503min vs 248min — y quedan fuera del HPO, "
             "pero SIGUEN reentrenándose con defaults todos los meses). "
             "'trees' = solo random_forest(_clf)/xgboost(_clf).",
    )
    args = p.parse_args()
    if args.use_optuna and args.hpo_scope is None:
        p.error("--use-optuna requiere --hpo-scope {all,no-networks,trees} — sin default silencioso.")
    return args


def build_combos(
    granularities: List[str],
    use_optuna: bool,
    skip_lstm: bool = False,
    optuna_only_trees: bool = False,
    optuna_only_networks: bool = False,
    hpo_scope: Optional[str] = None,
) -> List[Tuple[str, str, int]]:
    """
    Construye la lista de combos (model_name, granularity, horizon) a
    reentrenar, aplicando todos los filtros de CLI. Extraída de main() para
    poder testear la partición HPO/default del reentreno mensual (24 + 56 =
    80, sin solape) sin lanzar ningún entrenamiento real.
    """
    combos: List[Tuple[str, str, int]] = []
    for gran in granularities:
        for model_name in DAILY_MODELS:
            if skip_lstm and model_name in SEQUENCE_MODELS:
                continue
            if use_optuna and optuna_only_trees and model_name not in TREE_MODELS:
                continue
            if use_optuna and optuna_only_networks and model_name not in SEQUENCE_MODELS:
                continue
            # Con --use-optuna: el scope decide QUÉ entra en la búsqueda HPO
            # (baseline y stacking nunca entran — van siempre en el run
            # default). Sin scope explícito (llamada directa a build_combos,
            # no vía CLI — el CLI exige --hpo-scope con --use-optuna) cae a
            # HPO_MODELS completo, el comportamiento histórico.
            if use_optuna:
                scope_models = HPO_SCOPES[hpo_scope] if hpo_scope else HPO_MODELS
                if model_name not in scope_models:
                    logger.debug("SKIP (fuera de hpo_scope=%s): %s", hpo_scope or "HPO_MODELS", model_name)
                    continue
            # Con --no-optuna --hpo-scope=X (pasada de completado del mismo
            # mes tras una pasada --use-optuna --hpo-scope=X): en daily, los
            # modelos de ese scope ya se cubrieron — no reentrenar el mismo
            # combo dos veces. Modelos fuera del scope (p.ej. redes en
            # scope=no-networks) NO se excluyen: siguen yendo con defaults.
            elif hpo_scope and gran == "daily" and model_name in HPO_SCOPES[hpo_scope]:
                logger.debug("SKIP (ya cubierto por la pasada hpo, scope=%s): %s", hpo_scope, model_name)
                continue
            for horizon in HORIZONS:
                # (monthly, h=21) se excluye: n=283 filas mensuales históricas
                # produce <2 folds viables en walk-forward (embargo mínimo 21p).
                # Ref: AUDITORIA_CIERRE_RETRAINING.md §1 "Monthly h=21 — hueco por diseño".
                if gran == "monthly" and horizon == 21:
                    logger.debug("SKIP (monthly/h=21, insuficientes folds WF): %s", model_name)
                    continue
                combos.append((model_name, gran, horizon))
    return combos


def main() -> None:
    args = parse_args()

    granularities = GRANULARITIES if args.granularity == "all" else [args.granularity]
    use_optuna    = args.use_optuna
    run_tag       = args.run_tag
    git_commit    = _get_git_commit()

    logger.info("=" * 70)
    logger.info("retrain_all_production_models.py")
    logger.info("  git_commit  : %s", git_commit)
    logger.info("  granularities: %s", granularities)
    logger.info("  use_optuna  : %s", use_optuna)
    logger.info("  run_tag     : %s", run_tag)
    logger.info("  skip_lstm   : %s", args.skip_lstm)
    logger.info("  hpo_scope   : %s", args.hpo_scope)
    logger.info("  dry_run     : %s", args.dry_run)
    logger.info("=" * 70)

    combos = build_combos(
        granularities,
        use_optuna,
        skip_lstm=args.skip_lstm,
        optuna_only_trees=args.optuna_only_trees,
        optuna_only_networks=args.optuna_only_networks,
        hpo_scope=args.hpo_scope,
    )

    total = len(combos)
    logger.info("Total de combos a reentrenar: %d", total)

    n_success = 0
    n_skipped = 0
    n_error   = 0

    for i, (model_name, gran, horizon) in enumerate(combos, 1):
        run_key = f"{TICKER}_{model_name}_{gran}_{horizon}d"

        # Idempotencia: saltar si ya se entrenó hoy con el mismo run_tag.
        # run_tag en el prefijo del pkl garantiza que hpo y default no colisionen.
        if not args.dry_run and _model_already_retrained_today(
            model_name, gran, horizon, MODEL_DIR, run_tag=run_tag
        ):
            logger.info("[%d/%d] SKIP (ya entrenado hoy, run_tag=%s): %s", i, total, run_tag, run_key)
            n_skipped += 1
            continue

        logger.info("[%d/%d] Entrenando: %s (run_tag=%s) ...", i, total, run_key, run_tag)

        success, msg = retrain_combo(
            model_name=model_name,
            granularity=gran,
            horizon=horizon,
            use_optuna=use_optuna,
            git_commit=git_commit,
            dry_run=args.dry_run,
            run_tag=run_tag,
        )

        if success:
            n_success += 1
            logger.info("[%d/%d] ✓ %s — %s", i, total, run_key, msg)
        else:
            n_error += 1
            logger.error("[%d/%d] ✗ %s — %s", i, total, run_key, msg)

    logger.info("=" * 70)
    logger.info(
        "RESUMEN: %d/%d exitosos, %d saltados, %d errores.",
        n_success, total, n_skipped, n_error,
    )
    logger.info("=" * 70)

    if n_error > 0:
        sys.exit(1)


if __name__ == "__main__":
    main()
