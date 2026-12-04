#!/usr/bin/env python3
"""
scripts/monthly_retrain.py
=============================
Entrypoint del reentreno mensual de los 80 modelos públicos.

POR QUÉ ES PYTHON Y NO BASH:
  El lock de exclusión mutua con la cola de usuarios (scripts/run_job_worker.py)
  es un advisory lock de SESIÓN de Postgres (pg_try_advisory_lock). Un
  `docker exec ... psql -c "SELECT pg_advisory_lock(...)"` cierra la sesión
  al terminar ese comando y libera el lock de inmediato — el reentreno
  correría horas creyéndose protegido sin estarlo, y el fallo solo se
  manifestaría como OOM cuando un job de usuario arrancara en paralelo. Por
  eso este script abre UNA conexión dedicada al arrancar, toma el lock, y la
  mantiene viva (sin cerrarla) durante las 9 fases — ver scripts/retrain_lock.py.

QUÉ HACE ESTE SCRIPT (9 fases, en orden estricto — cada una aborta las
siguientes si falla):
  1. LOCK        — pg_try_advisory_lock, reintenta cada 60s hasta 30 min.
  2. GATE         — aborta si market_features.SPY tiene más de MAX_DATE_LAG_DAYS
                    días de antigüedad, o si hay .pkl huérfanos en disco
                    (preflight disco->BD, ver check_no_orphaned_pkls()).
  3. SNAPSHOT     — guarda is_deployed=TRUE actual en tabla deployment_snapshots
                    (rollback; migración 041, propuesta, no aplicada).
  4. ENTRENO      — retrain_all_production_models.py, SIEMPRE 2 pasadas:
                    (1) DEFAULTS --no-optuna --granularity all --run-tag
                        default, sin --hpo-scope -> cubre los 80 slots,
                        incluidos los 18 daily del scope HPO. Fatal.
                    (2) HPO --use-optuna --granularity daily --run-tag hpo
                        --hpo-scope no-networks, con MODEL_DIR=models/hpo.
                        Comparativa informativa, NO bloquea. Produce 2
                        variantes (default + hpo) por slot en esos 18 combos.
  5. PROMOCION    — UPDATE is_deployed por slot, coincide con get_best_model().
                    Siempre promociona la variante 'default' de la raíz: los
                    .pkl de HPO viven en models/hpo/ y son invisibles al glob
                    plano de get_best_model().
  6. ETIQUETADO   — compute_degeneration_flags.py --hpo-dir models/hpo
                    (flags de los slots servidos + la comparativa HPO;
                    reporta, no bloquea).
  7. ARTEFACTOS   — backfill_public_artifacts.py (model_artifacts para /predictions/model).
  8. RETENCION    — conserva 2 generaciones de .pkl por slot, borra el resto.
                    Se corre dos veces: sobre la raíz (variantes default) y
                    sobre models/hpo/ (variantes hpo).
  9. VERIFICACION — compara lo servido por la API con lo esperado (HTTP) y que
                    cada run servible tenga fila en model_artifacts. Cualquier
                    fallo aquí (divergencia real O API inalcanzable) aborta
                    con PhaseFailure — nunca status=OK sin haber verificado.

QUÉ NO HACE:
  No reutiliza best_hyperparams guardados (línea roja de leakage). Cada
  combo calcula sus hiperparámetros desde cero: HPO nested dentro del
  walk-forward (--use-optuna, solo HPO_SCOPE/daily, pasada informativa
  mensual bajo models/hpo/) o defaults del modelo (--no-optuna, siempre;
  es la variante que sirve la web).

USO:
  cd $HOME/TFG/version_final
  source venv/bin/activate
  export DATABASE_URL=postgresql:///market_data
  python scripts/monthly_retrain.py --dry-run
  python scripts/monthly_retrain.py

El wrapper scripts/monthly_retrain.sh orquesta `docker compose run --rm`
(con nice -n 19 — no `docker exec` en el worker productivo, ver ese
fichero), captura el log y notifica por Telegram — parseando la línea
"[MONTHLY_RETRAIN_RESULT] status=... " que este script imprime siempre al
terminar (éxito, aborto o fallo).
"""

from __future__ import annotations

import argparse
import glob
import logging
import os
import subprocess
import sys
import time
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional, Tuple

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from sqlalchemy import create_engine, text  # noqa: E402

from scripts.retrain_lock import try_acquire, release  # noqa: E402

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
)
logger = logging.getLogger("monthly_retrain")

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
TICKER = "SPY"
DB_URL = os.getenv("DATABASE_URL", "postgresql:///market_data")
MODEL_DIR = os.getenv("MODEL_DIR", "models/")
# Los .pkl del HPO viven en un SUBDIRECTORIO de MODEL_DIR a propósito:
# get_best_model(), retention_cleanup() y preflight_orphaned_pkls() usan un
# glob PLANO sobre la raíz de MODEL_DIR, así que nada bajo models/hpo/ es
# visible para esos tres — el modelo servido es SIEMPRE la variante 'default'
# de la raíz y el HPO queda como comparativa informativa. Misma convención
# que models/users/ y models/_pendiente/.
HPO_MODEL_DIR = os.path.join(MODEL_DIR, "hpo")
RETENTION_KEEP_N = int(os.getenv("RETRAIN_RETENTION_KEEP_N", "2"))
# M1: monthly_retrain.py corre en su propio contenedor (docker compose run
# --rm --no-deps), así que "localhost" es ESE contenedor, no el backend —
# localhost:8000 nunca respondía (Connection refused). En la red interna de
# Compose el backend es http://backend:8000 (nombre del servicio en
# docker-compose.yml). Configurable por env var para local/tests.
API_BASE_URL = os.getenv("RETRAIN_API_BASE_URL", "http://backend:8000")

LOCK_RETRY_INTERVAL_SECONDS = 60
LOCK_RETRY_TIMEOUT_SECONDS = 30 * 60

# Alcance del HPO mensual (--hpo-scope de retrain_all_production_models.py).
# 'no-networks' = HPO_MODELS - SEQUENCE_MODELS = {ridge, lasso, random_forest,
# random_forest_clf, xgboost, xgboost_clf}, 6 modelos × 3 horizontes (1, 5,
# 21) = 18 combos daily. Las redes (lstm, gru) quedan fuera: se reentrenan
# solo con defaults en la pasada DEFAULTS, calculadas desde cero (cero
# leakage), sin búsqueda de hiperparámetros. Ver
# scripts/retrain_all_production_models.py::HPO_SCOPES para la definición
# exacta y el coste medido de cada scope.
HPO_SCOPE = "no-networks"


class PhaseFailure(Exception):
    """Aborta el resto de fases. `phase` y `reason` se usan en el mensaje final."""

    def __init__(self, phase: str, reason: str):
        self.phase = phase
        self.reason = reason
        super().__init__(f"[{phase}] {reason}")


# =============================================================================
# FASE 1 — LOCK
# =============================================================================

def acquire_lock_or_timeout(conn) -> None:
    deadline = time.monotonic() + LOCK_RETRY_TIMEOUT_SECONDS
    attempt = 0
    while True:
        attempt += 1
        if try_acquire(conn):
            logger.info("[FASE 1] Lock adquirido (intento %d).", attempt)
            return
        if time.monotonic() >= deadline:
            raise PhaseFailure(
                "LOCK",
                f"No se obtuvo el lock tras {LOCK_RETRY_TIMEOUT_SECONDS // 60} min de "
                f"reintentos ({attempt} intentos) — la cola de jobs de usuario lo "
                "tiene ocupado. Sin entrenar.",
            )
        logger.info(
            "[FASE 1] Lock ocupado (intento %d) — reintentando en %ds (límite %d min).",
            attempt, LOCK_RETRY_INTERVAL_SECONDS, LOCK_RETRY_TIMEOUT_SECONDS // 60,
        )
        time.sleep(LOCK_RETRY_INTERVAL_SECONDS)


# =============================================================================
# FASE 2 — GATE DE FRESCURA
# =============================================================================

# Tolerancia de antigüedad máxima en días NATURALES sobre max(date) de
# market_features. NO se cuenta en días hábiles: un festivo de mercado
# (Acción de Gracias, Viernes Santo, Año Nuevo...) no genera barra nueva y un
# gate que contara lunes-viernes sin calendario NYSE abortaría un reentreno
# válido — con cadencia mensual, tropezar con uno es cuestión de tiempo.
# Mismo mecanismo que daily_pipeline_cron.sh::MAX_DATE_LAG_DAYS (4), pero más
# estricto por defecto porque aquí el coste de datos viejos es reemplazar 80
# modelos por otros peores, no solo un aviso.
MAX_DATE_LAG_DAYS = int(os.getenv("RETRAIN_MAX_DATE_LAG_DAYS", "5"))


def _freshness_lag_reason(max_date, today, max_lag_days: int) -> Optional[str]:
    """
    None si max_date está dentro de tolerancia; si no, el motivo del aborto.
    Función pura (sin BD) para poder testear la aritmética de días sin
    levantar Postgres — ver check_freshness() para la parte que sí la toca.
    """
    if max_date is None:
        return "market_features vacío"
    lag_days = (today - max_date).days
    if lag_days > max_lag_days:
        return f"max(date)={max_date} tiene {lag_days}d de antigüedad (tolerancia {max_lag_days}d)"
    return None


def check_freshness(engine) -> None:
    with engine.connect() as conn:
        max_date = conn.execute(
            text("SELECT max(date) FROM market_features WHERE ticker = :ticker"),
            {"ticker": TICKER},
        ).scalar()

    today = datetime.now(tz=timezone.utc).date()
    reason = _freshness_lag_reason(max_date, today, MAX_DATE_LAG_DAYS)
    if reason is not None:
        raise PhaseFailure(
            "GATE",
            f"{reason} en market_features para ticker={TICKER}. Abortando sin "
            "tocar nada: nunca reentrenar sobre datos viejos.",
        )
    lag_days = (today - max_date).days
    logger.info(
        "[FASE 2] Gate de frescura OK: max(date)=%s (%dd de antigüedad, tolerancia %dd).",
        max_date, lag_days, MAX_DATE_LAG_DAYS,
    )


def preflight_orphaned_pkls(engine, model_dir: str) -> List[str]:
    """
    Preflight de huérfanos, SOLO en una dirección: disco -> BD.

    Para cada .pkl en la RAÍZ de model_dir (glob plano, el mismo que usa
    get_best_model() — no desciende a subdirectorios, así que ni
    models/users/{id}/ ni models/_pendiente/ entran aquí; _pendiente/
    contiene modelos apartados a mano a propósito, no se tocan ni se
    incluyen), comprueba que existe una fila PÚBLICA (owner_user_id IS NULL)
    en model_runs con ese model_path.

    Deliberadamente NO se comprueba al revés (filas con model_path muerto):
    en producción hay cientos de filas históricas así — restos de
    mediciones antiguas con MODEL_DIR redirigido a /tmp, runs previos a
    alguna limpieza — inofensivas y ruidosas. Comprobar esa dirección
    dispararía el preflight con todo ese ruido histórico sin motivo real.

    Va en la Fase 2 (no en la 5): toparse con un huérfano tras horas de
    entreno y abortar justo al promocionar es el peor momento posible.
    """
    pkl_paths = sorted(glob.glob(os.path.join(model_dir, "*.pkl")))
    if not pkl_paths:
        return []

    with engine.connect() as conn:
        rows = conn.execute(
            text(
                "SELECT model_path FROM model_runs "
                "WHERE owner_user_id IS NULL AND model_path IS NOT NULL"
            )
        ).fetchall()
    known_basenames = {os.path.basename(r.model_path) for r in rows}

    return [
        os.path.basename(p) for p in pkl_paths
        if os.path.basename(p) not in known_basenames
    ]


def check_no_orphaned_pkls(engine, model_dir: str) -> None:
    orphans = preflight_orphaned_pkls(engine, model_dir)
    if orphans:
        raise PhaseFailure(
            "GATE",
            f"{len(orphans)} .pkl en la raíz de {model_dir} sin fila pública en "
            f"model_runs (disco -> BD): {orphans}. Abortando sin entrenar: "
            "toparse con esto tras horas de entreno, al promocionar, sería peor.",
        )
    logger.info("[FASE 2] Preflight de huérfanos OK: 0 .pkl sin fila pública en model_runs.")


# =============================================================================
# FASE 3 — SNAPSHOT
# =============================================================================

def _deployment_snapshots_table_exists(engine) -> bool:
    with engine.connect() as conn:
        n = conn.execute(
            text(
                "SELECT count(*) FROM information_schema.tables "
                "WHERE table_name = 'deployment_snapshots'"
            )
        ).scalar_one()
    return n == 1


def snapshot_deployed(engine, dry_run: bool = False) -> str:
    """
    Snapshot de is_deployed=TRUE en la tabla `deployment_snapshots`
    (migración 041, PROPUESTA — no aplicada, ver
    database/migrations/041_deployment_snapshots.sql).

    Antes vivía en un fichero de texto bajo logs/ — verificado en el
    docker-compose.yml del servidor: logs/ no está montado como volumen en
    el worker (solo models_data y el secreto de GCP), así que el snapshot se
    perdía en el primer `docker compose up -d --force-recreate`, el ciclo de
    despliegue normal. Sin la tabla, esta fase ABORTA en vez de degradar
    silenciosamente a un fichero efímero — eso resucitaría exactamente el
    bug que la motivó, solo que sin avisar.

    Una fila por slot público y por corrida; `snapshot_batch` (mismo
    timestamp en todas las filas de esta llamada) agrupa el lote para poder
    revertir la promoción de un mes concreto — procedimiento documentado en
    el comentario de columna de la migración.
    """
    if not _deployment_snapshots_table_exists(engine):
        raise PhaseFailure(
            "SNAPSHOT",
            "La tabla deployment_snapshots no existe. Aplica la migración 041 "
            "(database/migrations/041_deployment_snapshots.sql, propuesta) antes "
            "de correr el reentreno mensual en producción — sin ella no hay "
            "snapshot de rollback que sobreviva al ciclo de despliegue normal.",
        )

    with engine.connect() as conn:
        rows = conn.execute(
            text(
                "SELECT id, ticker, model_name, granularity, horizon, run_tag, model_path "
                "FROM model_runs WHERE is_deployed = TRUE AND owner_user_id IS NULL ORDER BY id"
            )
        ).fetchall()

    batch = datetime.now(tz=timezone.utc)

    if dry_run:
        logger.info(
            "[FASE 3][DRY-RUN] Snapshotearía %d filas is_deployed=TRUE en deployment_snapshots (batch=%s).",
            len(rows), batch.isoformat(),
        )
        return batch.isoformat()

    with engine.begin() as conn:
        for r in rows:
            conn.execute(
                text(
                    "INSERT INTO deployment_snapshots "
                    "(snapshot_batch, model_run_id, ticker, model_name, granularity, horizon, run_tag, model_path) "
                    "VALUES (:batch, :model_run_id, :ticker, :model_name, :granularity, :horizon, :run_tag, :model_path)"
                ),
                {
                    "batch": batch, "model_run_id": r.id, "ticker": r.ticker,
                    "model_name": r.model_name, "granularity": r.granularity,
                    "horizon": r.horizon, "run_tag": r.run_tag, "model_path": r.model_path,
                },
            )

    logger.info(
        "[FASE 3] Snapshot de %d filas guardado en deployment_snapshots (batch=%s).",
        len(rows), batch.isoformat(),
    )
    return batch.isoformat()


# =============================================================================
# FASE 4 — ENTRENO
# =============================================================================

def _run_subprocess(cmd: List[str], env_overrides: Optional[Dict[str, str]] = None) -> int:
    logger.info("[FASE 4] Lanzando: %s", " ".join(cmd))
    env = {**os.environ, **env_overrides} if env_overrides else None
    proc = subprocess.run(cmd, cwd=PROJECT_ROOT, env=env)
    return proc.returncode


def run_training_pass(dry_run: bool = False) -> List[str]:
    """
    Dos pasadas SIEMPRE, en este orden:

      1) DEFAULTS (fatal): --no-optuna --granularity all --run-tag default,
         SIN --hpo-scope. Al no pasar --hpo-scope, esta pasada NO se salta
         los 18 slots daily del scope HPO — los cubre también con defaults,
         que es lo que la web sirve. Exit code != 0 -> PhaseFailure.

      2) HPO (NO fatal): --use-optuna --granularity daily --run-tag hpo
         --hpo-scope <HPO_SCOPE>, ejecutada con MODEL_DIR=HPO_MODEL_DIR para
         que sus .pkl caigan en models/hpo/ y queden invisibles al
         glob plano de serving. Exit code != 0 -> NO aborta: se loguea a
         ERROR y se añade un aviso a la lista devuelta.

    Devuelve la lista de avisos (vacía si la pasada HPO fue bien).
    """
    warnings: List[str] = []
    base = [sys.executable, os.path.join("scripts", "retrain_all_production_models.py")]

    # ── 1) DEFAULTS — fatal, cubre los 80 slots incluidos los 18 daily HPO ──
    logger.info("[FASE 4] Pasada 1/2 DEFAULTS: --no-optuna --granularity all --run-tag default (sin --hpo-scope).")
    cmd_default = base + ["--no-optuna", "--granularity", "all", "--run-tag", "default"]
    if dry_run:
        cmd_default.append("--dry-run")
    rc_default = _run_subprocess(cmd_default)
    if rc_default != 0:
        raise PhaseFailure("ENTRENO", f"Pasada --no-optuna --run-tag default terminó con exit code {rc_default}.")

    # ── 2) HPO — NO fatal, comparativa informativa en models/hpo/ ──
    os.makedirs(HPO_MODEL_DIR, exist_ok=True)
    logger.info(
        "[FASE 4] Pasada 2/2 HPO (informativa, no bloquea): --use-optuna --granularity daily "
        "--run-tag hpo --hpo-scope %s  [MODEL_DIR=%s]",
        HPO_SCOPE, HPO_MODEL_DIR,
    )
    cmd_hpo = base + ["--use-optuna", "--granularity", "daily", "--run-tag", "hpo", "--hpo-scope", HPO_SCOPE]
    if dry_run:
        cmd_hpo.append("--dry-run")
    rc_hpo = _run_subprocess(cmd_hpo, env_overrides={"MODEL_DIR": HPO_MODEL_DIR})
    if rc_hpo != 0:
        msg = f"Pasada HPO (--use-optuna --hpo-scope={HPO_SCOPE}) terminó con exit code {rc_hpo}."
        logger.error("[FASE 4] %s No bloquea: el modelo servido es la variante 'default'.", msg)
        warnings.append(msg)

    return warnings


# =============================================================================
# FASE 5 — PROMOCION
# =============================================================================

def _iter_public_slots():
    from scripts.retrain_all_production_models import DAILY_MODELS, HORIZONS, GRANULARITIES

    for gran in GRANULARITIES:
        for model_name in DAILY_MODELS:
            for horizon in HORIZONS:
                if gran == "monthly" and horizon == 21:
                    continue
                yield (TICKER, model_name, gran, horizon)


def promote_slot(engine, model_dir: str, ticker: str, model_name: str, granularity: str, horizon: int) -> Tuple[bool, str]:
    """
    Promociona el pkl que get_best_model() elegiría EN DISCO para este combo.
    Debe coincidir exactamente: se localiza la fila de model_runs por el
    basename del model_path (no por trained_at exacto — evita divergencias
    por formato de string ISO8601 con/sin offset de tz), owner_user_id IS
    NULL siempre (nunca promocionar un modelo privado de usuario).
    """
    from data_pipeline.ml.serialization import get_best_model

    try:
        _, best_meta = get_best_model(
            ticker=ticker, granularity=granularity, horizon=horizon,
            model_name=model_name, model_dir=model_dir,
        )
    except (FileNotFoundError, ValueError) as exc:
        return False, f"get_best_model() no encontró candidato en disco: {exc}"

    target_basename = os.path.basename(best_meta.model_path)

    with engine.begin() as conn:
        rows = conn.execute(
            text(
                "SELECT id, model_path FROM model_runs "
                "WHERE ticker = :ticker AND model_name = :model_name "
                "  AND granularity = :granularity AND horizon = :horizon "
                "  AND owner_user_id IS NULL AND status = 'ok'"
            ),
            {"ticker": ticker, "model_name": model_name, "granularity": granularity, "horizon": horizon},
        ).fetchall()

        winners = [r for r in rows if r.model_path and os.path.basename(r.model_path) == target_basename]
        if not winners:
            return False, (
                f"get_best_model() eligió '{target_basename}' pero no hay fila pública en "
                "model_runs con ese model_path — disco y BD divergirían."
            )
        winner_id = winners[0].id

        conn.execute(
            text(
                "UPDATE model_runs SET is_deployed = FALSE "
                "WHERE ticker = :ticker AND model_name = :model_name "
                "  AND granularity = :granularity AND horizon = :horizon "
                "  AND owner_user_id IS NULL AND id != :winner_id"
            ),
            {"ticker": ticker, "model_name": model_name, "granularity": granularity, "horizon": horizon, "winner_id": winner_id},
        )
        conn.execute(
            text("UPDATE model_runs SET is_deployed = TRUE WHERE id = :winner_id AND owner_user_id IS NULL"),
            {"winner_id": winner_id},
        )

    return True, f"is_deployed -> id={winner_id} ({target_basename})"


def verify_promotion_matches_disk(engine, model_dir: str) -> List[str]:
    """
    Devuelve la lista de divergencias entre is_deployed en BD y lo que
    get_best_model() elegiría en disco para los 80 slots públicos. Vacía si
    todo coincide. Usada al final de la Fase 5 (gate antes de continuar) y
    reutilizable como chequeo standalone (criterio de aceptación de la Fase 5).
    """
    from data_pipeline.ml.serialization import get_best_model

    divergences: List[str] = []
    for ticker, model_name, granularity, horizon in _iter_public_slots():
        slot_key = f"{ticker}/{model_name}/{granularity}/h={horizon}"
        try:
            _, best_meta = get_best_model(
                ticker=ticker, granularity=granularity, horizon=horizon,
                model_name=model_name, model_dir=model_dir,
            )
            expected_basename = os.path.basename(best_meta.model_path)
        except (FileNotFoundError, ValueError) as exc:
            divergences.append(f"{slot_key}: sin candidato en disco ({exc})")
            continue

        with engine.connect() as conn:
            deployed_path = conn.execute(
                text(
                    "SELECT model_path FROM model_runs "
                    "WHERE ticker = :ticker AND model_name = :model_name "
                    "  AND granularity = :granularity AND horizon = :horizon "
                    "  AND is_deployed = TRUE AND owner_user_id IS NULL"
                ),
                {"ticker": ticker, "model_name": model_name, "granularity": granularity, "horizon": horizon},
            ).scalar()

        deployed_basename = os.path.basename(deployed_path) if deployed_path else None
        if deployed_basename != expected_basename:
            divergences.append(
                f"{slot_key}: is_deployed={deployed_basename!r} pero disco elige {expected_basename!r}"
            )
    return divergences


def promote_all_slots(engine, model_dir: str, dry_run: bool = False) -> Dict[str, Any]:
    if dry_run:
        logger.info("[FASE 5][DRY-RUN] Simulando promoción para los 80 slots (sin UPDATE)...")
        divergences = verify_promotion_matches_disk(engine, model_dir)
        logger.info("[FASE 5][DRY-RUN] divergencias actuales (antes de promocionar): %d", len(divergences))
        return {"promoted": 0, "failed": 0, "divergences": divergences}

    n_promoted = 0
    failures: List[str] = []
    for ticker, model_name, granularity, horizon in _iter_public_slots():
        slot_key = f"{ticker}/{model_name}/{granularity}/h={horizon}"
        ok, msg = promote_slot(engine, model_dir, ticker, model_name, granularity, horizon)
        if ok:
            n_promoted += 1
            logger.info("[FASE 5] %s: %s", slot_key, msg)
        else:
            failures.append(f"{slot_key}: {msg}")
            logger.error("[FASE 5] %s: %s", slot_key, msg)

    if failures:
        raise PhaseFailure("PROMOCION", f"{len(failures)} slot(s) fallaron: {'; '.join(failures)}")

    divergences = verify_promotion_matches_disk(engine, model_dir)
    if divergences:
        raise PhaseFailure(
            "PROMOCION",
            f"{len(divergences)} divergencia(s) is_deployed vs disco tras promocionar: "
            f"{'; '.join(divergences)}",
        )

    logger.info("[FASE 5] %d/80 slots promocionados. 0 divergencias vs disco.", n_promoted)
    return {"promoted": n_promoted, "failed": 0, "divergences": []}


# =============================================================================
# FASE 6 — ETIQUETADO
# =============================================================================

def run_degeneration_flags(dry_run: bool = False, hpo_dir: Optional[str] = None) -> None:
    cmd = [sys.executable, os.path.join("scripts", "compute_degeneration_flags.py")]
    if hpo_dir:
        cmd += ["--hpo-dir", hpo_dir]
    if dry_run:
        cmd.append("--dry-run")
    logger.info("[FASE 6] Lanzando: %s", " ".join(cmd))
    proc = subprocess.run(cmd, cwd=PROJECT_ROOT)
    if proc.returncode != 0:
        raise PhaseFailure("ETIQUETADO", f"compute_degeneration_flags.py terminó con exit code {proc.returncode}.")


# =============================================================================
# FASE 7 — ARTEFACTOS
# =============================================================================

def run_backfill_artifacts(dry_run: bool = False) -> None:
    cmd = [sys.executable, os.path.join("scripts", "backfill_public_artifacts.py")]
    if dry_run:
        cmd.append("--dry-run")
    logger.info("[FASE 7] Lanzando: %s", " ".join(cmd))
    proc = subprocess.run(cmd, cwd=PROJECT_ROOT)
    if proc.returncode != 0:
        raise PhaseFailure("ARTEFACTOS", f"backfill_public_artifacts.py terminó con exit code {proc.returncode}.")


# =============================================================================
# FASE 8 — RETENCION
# =============================================================================

def retention_cleanup(model_dir: str, keep_n: int = RETENTION_KEEP_N, dry_run: bool = False) -> List[str]:
    """
    Conserva las `keep_n` generaciones más recientes (por trained_at) de
    cada slot (ticker, model_name, granularity, horizon) y borra el resto.
    Lee metadata real de cada pkl (load_model) en vez de parsear el nombre
    de fichero — _parse_filename() no separa run_tag de model_name y
    misclasificaría los pkls con run_tag en el nombre.
    """
    from data_pipeline.ml.serialization import load_model

    by_slot: Dict[Tuple[str, str, str, int], List[Tuple[str, str]]] = {}
    for path in sorted(glob.glob(os.path.join(model_dir, "*.pkl"))):
        try:
            _, meta = load_model(path)
        except Exception as exc:
            logger.warning("[FASE 8] No se pudo leer '%s' para retención: %s", path, exc)
            continue
        key = (meta.ticker, meta.model_name, meta.granularity, meta.horizon)
        by_slot.setdefault(key, []).append((meta.trained_at, path))

    acted: List[str] = []
    for key, versions in by_slot.items():
        versions.sort(key=lambda v: v[0])  # trained_at ascendente
        to_delete = versions[:-keep_n] if len(versions) > keep_n else []
        for _, path in to_delete:
            if dry_run:
                logger.info("[FASE 8][DRY-RUN] Borraría (generación antigua, slot=%s): %s", key, path)
            else:
                os.remove(path)
                logger.info("[FASE 8] Borrado (generación antigua, slot=%s): %s", key, path)
            acted.append(path)

    logger.info("[FASE 8] %d fichero(s) %s (keep_n=%d).", len(acted), "a borrar" if dry_run else "borrados", keep_n)
    return acted


# =============================================================================
# FASE 9 — VERIFICACION FINAL
# =============================================================================

def _verify_performance_endpoint(api_base_url: str) -> List[str]:
    """
    Compara lo que sirve GET /api/v1/models/performance (sin auth) contra
    is_deployed en BD, vía HTTP, para los 8 grupos (granularity, horizon).

    M2: "no se pudo contactar la API" es un FALLO de esta comprobación, no
    un resultado distinto de "hay una divergencia" — en ambos casos no se
    pudo confirmar que lo servido coincide con lo esperado, y eso es
    exactamente lo que esta fase existe para garantizar. El llamador
    (verify_final) trata cualquier entrada de la lista devuelta como fallo.
    """
    import json
    import urllib.error
    import urllib.request

    from scripts.retrain_all_production_models import GRANULARITIES, HORIZONS

    failures: List[str] = []
    seen: set = set()
    for gran in GRANULARITIES:
        for horizon in HORIZONS:
            if gran == "monthly" and horizon == 21:
                continue
            if (gran, horizon) in seen:
                continue
            seen.add((gran, horizon))

            url = f"{api_base_url}/api/v1/models/performance?ticker={TICKER}&granularity={gran}&horizon={horizon}"
            try:
                with urllib.request.urlopen(url, timeout=15) as resp:
                    status = resp.status
                    body = json.loads(resp.read().decode("utf-8"))
            except urllib.error.URLError as exc:
                failures.append(f"{gran}/h={horizon}: no se pudo contactar la API en {api_base_url} ({exc})")
                continue
            except Exception as exc:
                failures.append(f"{gran}/h={horizon}: error inesperado ({exc})")
                continue

            if status != 200:
                failures.append(f"{gran}/h={horizon}: HTTP {status}")
                continue
            n_models = body.get("n_models", 0)
            if n_models == 0:
                failures.append(f"{gran}/h={horizon}: n_models=0 (esperados 10)")

    if failures:
        logger.warning("[FASE 9] performance endpoint: %d grupo(s) con problemas: %s", len(failures), failures)
    else:
        logger.info("[FASE 9] performance endpoint OK para los %d grupos (granularity, horizon).", len(seen))
    return failures


def _verify_model_artifacts_coverage(engine) -> List[str]:
    """
    M3: la Fase 7 (ARTEFACTOS) existe para llenar model_artifacts —
    GET /models/performance lee is_deployed de model_runs y puede devolver
    200 aunque model_artifacts esté vacía para esos runs (404 real en
    POST /predictions/model). Mismo criterio "servible" que
    scripts/backfill_public_artifacts.py::SERVIBLE_QUERY: is_deployed=TRUE,
    status='ok', model_name<>'baseline_mean' (excluido — la UI lo usa solo
    como referencia B&H, nunca se predice con él), owner_user_id IS NULL.
    """
    with engine.connect() as conn:
        rows = conn.execute(
            text(
                """
                SELECT mr.id, mr.ticker, mr.model_name, mr.granularity, mr.horizon
                FROM model_runs mr
                LEFT JOIN model_artifacts ma ON ma.model_run_id = mr.id
                WHERE mr.is_deployed = TRUE
                  AND mr.status = 'ok'
                  AND mr.model_name <> 'baseline_mean'
                  AND mr.owner_user_id IS NULL
                  AND ma.model_run_id IS NULL
                """
            )
        ).fetchall()

    failures = [
        f"model_run_id={r.id} {r.ticker}/{r.model_name}/{r.granularity}/h={r.horizon}: "
        "sin fila en model_artifacts (POST /predictions/model daría 404)"
        for r in rows
    ]
    if failures:
        logger.warning("[FASE 9] model_artifacts: %d run(s) servibles sin artifact: %s", len(failures), failures)
    else:
        logger.info("[FASE 9] model_artifacts OK: todos los runs servibles desplegados tienen artifact.")
    return failures


def _verify_predictions_endpoint_sample(api_base_url: str, engine, n_samples: int = 3) -> List[str]:
    """
    M3 (opcional): si RETRAIN_VERIFY_EMAIL/RETRAIN_VERIFY_PASSWORD están
    configuradas, hace login real (auto-registrando la cuenta si no existe)
    y llama POST /predictions/model para una muestra de model_runs
    promocionados — prueba el camino de serving completo, no solo que la
    fila de model_artifacts exista. Sin credenciales, se omite (best-effort,
    nunca bloquea verify_failures=0 por falta de una credencial de prueba
    opcional). Las credenciales SIEMPRE vienen de env vars, nunca hardcodeadas.
    """
    import json
    import urllib.error
    import urllib.request

    email = os.getenv("RETRAIN_VERIFY_EMAIL")
    password = os.getenv("RETRAIN_VERIFY_PASSWORD")
    if not email or not password:
        logger.info(
            "[FASE 9] RETRAIN_VERIFY_EMAIL/RETRAIN_VERIFY_PASSWORD no configuradas — "
            "se omite la prueba real de POST /predictions/model (chequeo opcional; "
            "la comprobación obligatoria es _verify_model_artifacts_coverage())."
        )
        return []

    def _post_json(path: str, payload: dict, token: Optional[str] = None):
        url = f"{api_base_url}{path}"
        headers = {"Content-Type": "application/json"}
        if token:
            headers["Authorization"] = f"Bearer {token}"
        req = urllib.request.Request(
            url, data=json.dumps(payload).encode("utf-8"), headers=headers, method="POST",
        )
        try:
            with urllib.request.urlopen(req, timeout=30) as resp:
                return resp.status, json.loads(resp.read().decode("utf-8"))
        except urllib.error.HTTPError as exc:
            body = exc.read().decode("utf-8", errors="replace")
            return exc.code, body
        except urllib.error.URLError as exc:
            return None, str(exc)

    # Auto-registro idempotente: /register responde siempre 202 exista o no
    # el email (cierre de enumeración de cuentas), así que el resultado se
    # descarta a propósito sin mirar el status — el login siguiente es la
    # comprobación real.
    _post_json("/api/v1/auth/register", {"email": email, "password": password})

    status, body = _post_json("/api/v1/auth/login", {"email": email, "password": password})
    if status != 200:
        return [f"login de verificación falló (HTTP {status}): {body}"]
    token = body.get("access_token") if isinstance(body, dict) else None
    if not token:
        return [f"login de verificación no devolvió access_token: {body}"]

    with engine.connect() as conn:
        rows = conn.execute(
            text(
                "SELECT id FROM model_runs WHERE is_deployed = TRUE AND status = 'ok' "
                "AND model_name <> 'baseline_mean' AND owner_user_id IS NULL "
                "ORDER BY random() LIMIT :n"
            ),
            {"n": n_samples},
        ).fetchall()

    failures: List[str] = []
    for row in rows:
        status, body = _post_json("/api/v1/predictions/model", {"model_run_id": row.id}, token=token)
        if status != 200:
            failures.append(f"model_run_id={row.id}: POST /predictions/model devolvió HTTP {status} ({body})")

    if failures:
        logger.warning("[FASE 9] predictions/model (muestra real): %d fallo(s): %s", len(failures), failures)
    else:
        logger.info("[FASE 9] predictions/model (muestra real de %d) OK.", len(rows))
    return failures


def verify_final(engine, api_base_url: str) -> List[str]:
    """
    M2: cualquier fallo aquí — divergencia real O API inalcanzable — es un
    FALLO de esta fase, no un aviso. No poder verificar no es lo mismo que
    verificar bien; el llamador (main()) convierte una lista no vacía en
    PhaseFailure("VERIFICACION", ...), nunca en status=OK.
    """
    failures: List[str] = []
    failures += _verify_performance_endpoint(api_base_url)
    failures += _verify_model_artifacts_coverage(engine)
    failures += _verify_predictions_endpoint_sample(api_base_url, engine)
    return failures


# =============================================================================
# MAIN
# =============================================================================

def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--dry-run", action="store_true", help="Ejecuta todas las fases en modo simulación (sin escribir).")
    return p.parse_args()


def main() -> int:
    args = parse_args()
    dry_run = args.dry_run
    today = datetime.now(tz=timezone.utc)

    logger.info("=" * 70)
    logger.info("monthly_retrain.py — %s UTC", today.isoformat())
    logger.info("  dry_run      : %s", dry_run)
    logger.info("=" * 70)

    lock_engine = create_engine(DB_URL, pool_size=1, max_overflow=0)
    lock_conn = lock_engine.connect()
    engine = create_engine(DB_URL, pool_pre_ping=True)

    try:
        acquire_lock_or_timeout(lock_conn)

        check_freshness(engine)
        check_no_orphaned_pkls(engine, MODEL_DIR)
        snapshot_deployed(engine, dry_run=dry_run)
        training_warnings = run_training_pass(dry_run=dry_run)
        promo_result = promote_all_slots(engine, MODEL_DIR, dry_run=dry_run)
        run_degeneration_flags(dry_run=dry_run, hpo_dir=HPO_MODEL_DIR)
        run_backfill_artifacts(dry_run=dry_run)
        retention_cleanup(MODEL_DIR, keep_n=RETENTION_KEEP_N, dry_run=dry_run)
        retention_cleanup(HPO_MODEL_DIR, keep_n=RETENTION_KEEP_N, dry_run=dry_run)
        verify_failures = verify_final(engine, API_BASE_URL)

        # M2: un fallo de verificación (divergencia real O API inalcanzable)
        # es un FALLO de esta fase — nunca status=OK. No poder verificar no
        # es lo mismo que verificar bien: si esto no abortara, el cron podría
        # promocionar 80 modelos, no verificar nada, y mandar un Telegram verde.
        if verify_failures:
            raise PhaseFailure(
                "VERIFICACION",
                f"{len(verify_failures)} problema(s) en la verificación final "
                f"(divergencias o API inalcanzable): {verify_failures}",
            )

        hpo_ok = not training_warnings
        if training_warnings:
            logger.warning("[FASE 4] Avisos de la pasada HPO (no bloquean):")
            for w in training_warnings:
                logger.warning("  - %s", w)

        logger.info(
            "[MONTHLY_RETRAIN_RESULT] status=OK hpo_ok=%s promoted=%d "
            "verify_failures=0 dry_run=%s",
            hpo_ok, promo_result["promoted"], dry_run,
        )
        return 0

    except PhaseFailure as exc:
        logger.error("[MONTHLY_RETRAIN_RESULT] status=FAILED phase=%s reason=%r", exc.phase, exc.reason)
        return 1
    except Exception as exc:  # pragma: no cover - infraestructura inesperada
        logger.error("[MONTHLY_RETRAIN_RESULT] status=FAILED phase=UNEXPECTED reason=%r", str(exc), exc_info=True)
        return 1
    finally:
        release(lock_conn)
        lock_conn.close()
        lock_engine.dispose()
        engine.dispose()


if __name__ == "__main__":
    sys.exit(main())
