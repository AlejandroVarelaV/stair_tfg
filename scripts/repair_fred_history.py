"""
scripts/repair_fred_history.py
================================
Reparación puntual (one-off) de las series de FRED rotas por el bug de
ventana de un solo día del cron diario (activo desde 2026-06-29 23:03):
fetch_start = last_date + 1 día cae exactamente en un valor que FRED aún no
ha publicado, sale vacío, y como fetch_start ya avanzó nadie vuelve a
pedirlo — el hueco queda NaN para siempre.

Repara, para un ticker y rango de fechas dado, SOLO sobre filas que YA
EXISTEN en market_features (nunca inserta filas nuevas — evita poblar la
BD con filas a medio rellenar):

  - vix_close                                    (FRED VIXCLS)
  - vix_sentiment                                (cascada de vix_close)
  - vix_level, vix_above_20, vix_above_30,
    vix_ratio_6m, vix_change_21d                 (cascada de vix_close)
  - fear_greed_proxy                             (cascada de vix_level/vix_ratio_6m)
  - yield_spread_10y3m                           (FRED GS10 - TB3MS)
  - fed_funds_rate, fed_funds_change_21d,
    fed_raising_cycle                            (FRED FEDFUNDS)

Reutiliza las mismas funciones de data_pipeline/tasks/ que usa el pipeline
de producción (fetch_vix_data, merge_sentiment, compute_vix_features,
compute_fear_greed_proxy, fetch_macro_data, compute_yield_spread,
compute_macro_features) — no reimplementa lógica de descarga de FRED ni de
cálculo de features. Las llama vía `.fn()` (patrón ya establecido en
scripts/backfill_features.py) porque este script corre fuera de un flow de
Prefect.

vix_sentiment y fed_funds_change_21d/fed_raising_cycle necesitan contexto
histórico amplio para sus cálculos rodantes (rolling 252d / diff 21d / shift
63d) — por eso --start por defecto (2026-05-01) deja ~2 meses de margen
antes del inicio real de la rotura (2026-06-30): ese margen es el que
calienta los rolling windows. Si se estrecha mucho la ventana, las primeras
filas de fear_greed_proxy/vix_sentiment pueden salir NaN por periodo de
calentamiento — no es un fallo del script, es la misma semántica de
min_periods que usa el resto del pipeline.

Uso:
    export FRED_API_KEY=<tu_clave>     # o cargar desde .env
    python -m scripts.repair_fred_history --db-url "postgresql:///market_data"

    # Ventana explícita:
    python -m scripts.repair_fred_history --db-url "..." \\
        --ticker SPY --start 2026-05-01 --end 2026-08-17

    # Solo simular, no escribe nada en BD:
    python -m scripts.repair_fred_history --db-url "..." --dry-run

Salida (exit code):
    0 = reparación (o simulación) completada.
    1 = no hay filas existentes en el rango pedido — nada que reparar.
    2 = argumentos inválidos (--start posterior a --end).
    3 = FRED devolvió vacío o falló para alguna serie — fallo explícito, NO
        best-effort. Es precisamente ese patrón (warning + seguir con datos
        parciales) el que causó el problema original; este script no lo repite.
    4 = el UPDATE no tocó exactamente una fila por cada fecha esperada
        (alguna fecha ya no existe en market_features, o casó más de una
        vez). Transacción revertida por completo — no se ha escrito nada.
"""

from __future__ import annotations

import argparse
import logging
import os
import sys
import time
from datetime import date, timedelta
from typing import Callable, Dict, List, TypeVar
from unittest.mock import patch

import numpy as np
import pandas as pd
from sqlalchemy import create_engine, text

import data_pipeline.tasks.ingestion as _ingestion_mod
import data_pipeline.tasks.macro_features as _macro_mod
from data_pipeline.tasks.sentiment import fetch_vix_data, merge_sentiment
from data_pipeline.tasks.ingestion import fetch_macro_data, compute_yield_spread
from data_pipeline.tasks.macro_features import (
    compute_vix_features,
    compute_macro_features,
    _fetch_fedfunds,
)
from data_pipeline.tasks.advanced_sentiment import compute_fear_greed_proxy

# ── Logging ──────────────────────────────────────────────────────────────────
log = logging.getLogger("repair_fred_history")

# Stub de get_run_logger para poder llamar task.fn() fuera de un flow Prefect
# (mismo patrón que scripts/backfill_features.py:71-78).
_task_log = logging.getLogger("repair_fred_history.tasks")


def _stub_get_run_logger():
    return _task_log


# ── Columnas objetivo de la reparación (orden = orden de impresión) ──────────
TARGET_COLUMNS: List[str] = [
    "vix_close", "vix_sentiment",
    "vix_level", "vix_above_20", "vix_above_30", "vix_ratio_6m", "vix_change_21d",
    "fear_greed_proxy",
    "yield_spread_10y3m",
    "fed_funds_rate", "fed_funds_change_21d", "fed_raising_cycle",
]

# Columnas de entrada necesarias para recalcular fear_greed_proxy
# (momentum_21d, is_bull_regime) — no forman parte de lo reparado, se leen
# tal cual están en BD (no están rotas, no se sobrescriben).
_INPUT_ONLY_COLUMNS: List[str] = ["momentum_21d", "is_bull_regime"]

# Series FRED para yield_spread_10y3m (igual que data_pipeline/config/settings.yaml).
# DGS10/DGS3MO, ambas DIARIAS — NO GS10/TB3MS (mensuales): verificado que el
# histórico de yield_spread_10y3m en market_features coincide exactamente
# (diff 0.0000) con DGS10-DGS3MO en spot-checks 2000-2022 y con precisión
# diaria durante todo mayo 2026; GS10-TB3MS nunca encaja a esa granularidad.
# Usar GS10/TB3MS aquí repetiría el mismo bug que corrige N1 en settings.yaml.
_FRED_YIELD_SERIES = [
    {"id": "DGS10", "name": "rate_10y"},
    {"id": "DGS3MO", "name": "rate_3m"},
]

# Reintentos propios para las llamadas a FRED.
#
# fetch_vix_data y fetch_macro_data están decoradas con
# @task(retries=3, retry_delay_seconds=60), pero este script las llama vía
# .fn() (fuera de un flow Prefect, para poder ejecutarse standalone) — eso
# salta el envoltorio de Prefect y con él sus reintentos. _fetch_fedfunds ni
# siquiera es una task de Prefect. Las tres son best-effort: ante un fallo de
# red/API devuelven vacío (DataFrame vacío o None) en vez de lanzar, así que
# aquí se reintenta explícitamente sobre el resultado vacío, no sobre una
# excepción. FRED falla de forma intermitente (~1 de cada 5 llamadas medido)
# — con 3 intentos y 60s de espera se cubre ese patrón sin cambiar el
# comportamiento final si los 3 intentos siguen vacíos (exit code 3, sin
# escribir nada — ver docstring del módulo).
_FRED_MAX_ATTEMPTS = 3
_FRED_RETRY_DELAY_SECONDS = 60

_T = TypeVar("_T")


def _is_empty_fetch_result(result) -> bool:
    if result is None:
        return True
    if isinstance(result, (pd.DataFrame, pd.Series)):
        return result.empty
    return False


def _fetch_with_retries(fetch_fn: Callable[[], _T], description: str) -> _T:
    """Reintenta ``fetch_fn()`` hasta ``_FRED_MAX_ATTEMPTS`` veces mientras
    el resultado sea vacío (DataFrame vacío o None), esperando
    ``_FRED_RETRY_DELAY_SECONDS`` entre intentos y logueando cada reintento.

    Si tras todos los intentos el resultado sigue vacío, se devuelve tal
    cual — el llamante mantiene su comportamiento actual (falla explícito,
    NO best-effort silencioso; ver exit code 3 en el docstring del módulo).
    """
    result: _T = None  # type: ignore[assignment]
    for attempt in range(1, _FRED_MAX_ATTEMPTS + 1):
        result = fetch_fn()
        if not _is_empty_fetch_result(result):
            return result
        if attempt < _FRED_MAX_ATTEMPTS:
            log.warning(
                "[%s] intento %d/%d devolvió vacío (FRED intermitente). "
                "Reintentando en %ds …",
                description, attempt, _FRED_MAX_ATTEMPTS, _FRED_RETRY_DELAY_SECONDS,
            )
            time.sleep(_FRED_RETRY_DELAY_SECONDS)
        else:
            log.warning(
                "[%s] intento %d/%d devolvió vacío. Sin más reintentos.",
                description, attempt, _FRED_MAX_ATTEMPTS,
            )
    return result


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--db-url", required=True, help="SQLAlchemy connection URL")
    parser.add_argument("--ticker", default="SPY", help="Ticker a reparar (default: SPY)")
    parser.add_argument("--start", default="2026-05-01", help="Fecha inicio ISO (default: 2026-05-01)")
    parser.add_argument("--end", default=date.today().isoformat(), help="Fecha fin ISO (default: hoy)")
    parser.add_argument("--dry-run", action="store_true", help="Calcula y muestra el diff, no escribe en BD")
    return parser.parse_args()


def _load_existing_rows(engine, ticker: str, start: date, end: date) -> pd.DataFrame:
    """Carga las filas YA EXISTENTES en market_features en [start, end].

    Estas son las ÚNICAS fechas candidatas a reparación: el script nunca
    inserta una fila nueva (evitaría poblar la BD con filas a medio rellenar
    para las que no se han calculado el resto de las ~70 columnas).
    """
    cols = ["date"] + _INPUT_ONLY_COLUMNS + TARGET_COLUMNS
    query = text(f"""
        SELECT {", ".join(cols)}
        FROM public.market_features
        WHERE ticker = :ticker AND date BETWEEN :start AND :end
        ORDER BY date ASC
    """)
    df = pd.read_sql(query, engine, params={"ticker": ticker, "start": start, "end": end})
    if df.empty:
        return df
    df["date"] = pd.to_datetime(df["date"])
    df = df.set_index("date")
    df.index.name = "date"
    return df


def _run_repair_pipeline(
    base_df: pd.DataFrame,
    ticker: str,
    db_url: str,
    vix_data: pd.DataFrame,
    macro_data: pd.DataFrame,
) -> pd.DataFrame:
    """Recalcula las TARGET_COLUMNS reutilizando las tasks de producción.

    Mismo orden que el flow real (daily_pipeline.py Paso 7.6 → 7.7 → 6 → B):
    merge_sentiment (vix_close + vix_sentiment) → compute_vix_features
    (vix_level/above_20/above_30/ratio_6m/change_21d) → compute_yield_spread
    → compute_macro_features (fed_funds_*) → compute_fear_greed_proxy
    (necesita vix_level/vix_ratio_6m ya calculados).
    """
    # merge_sentiment espera que 'vix_close' NO esté ya en el DataFrame
    # (lo añade vía join); se lo quitamos del working copy.
    work_df = base_df.drop(columns=["vix_close"])
    featured_data: Dict[str, pd.DataFrame] = {ticker: work_df}

    # merge_sentiment y fetch_vix_data usan logging normal (no get_run_logger) —
    # no necesitan el stub.
    featured_data = merge_sentiment.fn(
        featured_data=featured_data,
        vix_data=vix_data,
        news_data=pd.DataFrame(),
        db_url=db_url,
    )

    with patch.object(_macro_mod, "get_run_logger", _stub_get_run_logger):
        featured_data = compute_vix_features.fn(featured_data=featured_data, db_url=db_url)

    featured_data = compute_yield_spread(macro_data=macro_data, featured_data=featured_data)

    with patch.object(_macro_mod, "get_run_logger", _stub_get_run_logger):
        featured_data = compute_macro_features.fn(featured_data=featured_data)

    featured_data = compute_fear_greed_proxy.fn(featured_data=featured_data)

    return featured_data[ticker]


def _build_diff(before: pd.DataFrame, after: pd.DataFrame) -> pd.DataFrame:
    """Tabla larga (date, column, valor_bd, valor_nuevo) de celdas que cambian.

    Un NaN → valor real cuenta como cambio. Un valor → valor distinto también
    (revisión histórica de FRED). Un valor idéntico, o NaN → NaN, no cuenta.
    """
    rows = []
    for col in TARGET_COLUMNS:
        old = before[col]
        new = after[col].reindex(old.index)
        for d in old.index:
            o, n = old.loc[d], new.loc[d]
            o_nan = pd.isna(o)
            n_nan = pd.isna(n)
            if o_nan and n_nan:
                continue
            if not o_nan and not n_nan and float(o) == float(n):
                continue
            rows.append({"date": d.date(), "column": col, "valor_bd": o, "valor_nuevo": n})
    return pd.DataFrame(rows)


def _update_targeted(engine, ticker: str, after: pd.DataFrame, dates: pd.DatetimeIndex) -> int:
    """UPDATE restringido a (ticker, date) + TARGET_COLUMNS — nunca toca
    ninguna otra columna de market_features, y nunca inserta una fila nueva.

    Por qué UPDATE y no INSERT ... ON CONFLICT DO UPDATE:
    Postgres evalúa los NOT NULL/CHECK de la fila candidata de un INSERT
    ANTES de intentar resolver el conflicto, incluso si ese conflicto va a
    terminar en un DO UPDATE que ni siquiera toca las columnas que fallan.
    Como el tuple candidato aquí solo trae (ticker, date) + las 12
    TARGET_COLUMNS, columnas NOT NULL de la tabla que no se mencionan (p.ej.
    adj_close) llegan NULL en esa fila candidata y Postgres revienta con
    NotNullViolation antes de llegar al DO UPDATE — reproducido con SQL puro
    en psql, no es un artefacto de pandas ni del índice. store_in_db() en
    storage.py no sufre esto porque envía SIEMPRE las ~70 columnas de
    all_cols. Un UPDATE puro no construye fila candidata en absoluto, así
    que estructuralmente no puede violar un NOT NULL de una columna que ni
    siquiera menciona — y de paso cumple por construcción lo que el
    docstring del módulo promete: nunca insertar una fila nueva.

    Serialización de NaN — DOUBLE PRECISION, no NULL:
    Los valores de `after[TARGET_COLUMNS]` son float64 de pandas; un NaN en
    una columna float64 SIGUE SIENDO float('nan') tras `.where(cond, None)`
    porque pandas no puede meter un Python None en un array float64 y lo
    coacciona de vuelta a np.nan — no es un no-op accidental, está verificado
    empíricamente (float64 con .where(notnull, None): el valor que llega a
    to_dict('records') sigue siendo `nan`, tipo float, nunca `None`).
    psycopg2/SQLAlchemy bindea ese float('nan') como el literal Postgres
    'NaN'::double precision, NO como NULL (verificado contra una tabla
    temporal: val=float('nan') → val IS NULL es false, val::text es 'NaN';
    val=None → IS NULL true). market_features.<TARGET_COLUMNS> son todas
    DOUBLE PRECISION y ya contienen NaN reales (no NULL) hoy por este mismo
    motivo — este UPDATE preserva esa semántica, no la cambia.

    Ejecución fila a fila, no executemany por lotes:
    Se necesita el rowcount EXACTO de cada UPDATE individual para poder
    detectar una fecha que no casa (0 filas tocadas). El rowcount agregado
    de un executemany por lotes no es fiable de forma consistente entre
    drivers DBAPI — aquí es precisamente lo que hay que verificar, así que
    se ejecuta una sentencia por fila y se suman los rowcounts reales.

    Todo ocurre dentro de una única transacción (engine.begin()): si el
    rowcount total no coincide con las filas esperadas, se lanza RuntimeError
    dentro del bloque `with`, lo que fuerza el ROLLBACK completo de todo lo
    ya aplicado antes de que la excepción se propague — todo o nada.

    Raises
    ------
    RuntimeError
        Si el rowcount total no coincide con `len(dates)`. Incluye qué
        fechas no casaron 1:1 (0 filas = ya no existen / no encajan; >1 es
        imposible dado el UNIQUE de (ticker, date), pero se comprueba
        igual). La transacción se revierte antes de propagar el error.
    """
    update_sql = text(f"""
        UPDATE public.market_features
        SET {", ".join(f"{c} = :{c}" for c in TARGET_COLUMNS)}
        WHERE ticker = :ticker AND date = :date
    """)

    payload = after.loc[dates, TARGET_COLUMNS].reset_index()
    payload["ticker"] = ticker
    # No-op para las TARGET_COLUMNS (float64 — ver docstring), documentado
    # explícitamente en vez de omitido en silencio.
    payload = payload.where(pd.notnull(payload), None)
    records = payload.to_dict("records")

    total_rowcount = 0
    mismatches: list = []
    with engine.begin() as conn:
        for record in records:
            result = conn.execute(update_sql, record)
            if result.rowcount != 1:
                mismatches.append((record["ticker"], record["date"], result.rowcount))
            total_rowcount += result.rowcount

        if total_rowcount != len(records):
            raise RuntimeError(
                f"UPDATE incompleto: se esperaban {len(records)} filas "
                f"tocadas (una por fecha), se tocaron {total_rowcount}. "
                f"Fechas que no casaron 1:1 (ticker, date, rowcount): "
                f"{mismatches}. Transacción revertida — no se ha escrito nada."
            )

    return total_rowcount


def main() -> int:
    args = _parse_args()

    _handler = logging.StreamHandler(sys.stdout)
    _handler.setFormatter(logging.Formatter("%(asctime)s | %(levelname)-7s | %(message)s"))
    log.addHandler(_handler)
    log.setLevel(logging.INFO)
    log.propagate = False

    ticker = args.ticker
    try:
        start = date.fromisoformat(args.start)
        end   = date.fromisoformat(args.end)
    except ValueError as exc:
        log.error("Fecha inválida en --start/--end: %s", exc)
        return 2
    if start > end:
        log.error("--start (%s) es posterior a --end (%s).", start, end)
        return 2

    if not os.environ.get("FRED_API_KEY"):
        log.error(
            "FRED_API_KEY no está en el entorno. Ejecuta "
            "'export $(grep -v \"^#\" .env | xargs)' o 'export FRED_API_KEY=<clave>'."
        )
        return 3

    log.info("=" * 70)
    log.info(
        "REPAIR FRED HISTORY — ticker=%s | [%s, %s] | dry_run=%s",
        ticker, start, end, args.dry_run,
    )
    log.info("=" * 70)

    engine = create_engine(args.db_url, pool_pre_ping=True)

    # ── 1. Cargar filas existentes (única fuente de fechas candidatas) ──────
    base_df = _load_existing_rows(engine, ticker, start, end)
    if base_df.empty:
        log.error(
            "No hay filas existentes en market_features para ticker=%s en "
            "[%s, %s]. Nada que reparar — este script nunca inserta filas nuevas.",
            ticker, start, end,
        )
        return 1
    log.info("[1] %d filas existentes cargadas de BD.", len(base_df))

    before = base_df[TARGET_COLUMNS].copy()

    # ── 2. VIX (FRED VIXCLS) ─────────────────────────────────────────────────
    # last_dates fabricado para forzar fetch_start = start. fetch_vix_data
    # siempre usa date.today() como fetch_end (no acepta --end explícito) —
    # se recorta el resultado a [start, end] después de la descarga.
    fabricated_last_dates = {ticker: start - timedelta(days=1)}
    log.info("[2] Descargando VIXCLS de FRED (fetch_start=%s) …", start)
    vix_data = _fetch_with_retries(
        lambda: fetch_vix_data.fn(last_dates=fabricated_last_dates), "VIXCLS",
    )
    if vix_data.empty:
        log.error(
            "FRED devolvió VACÍO para VIXCLS en el rango solicitado "
            "(fetch_start=%s). Puede ser un fallo real de FRED, de la API "
            "key, o de red — NO se continúa con un resultado parcial "
            "silencioso. Reintenta más tarde o revisa la clave.",
            start,
        )
        return 3
    vix_data = vix_data[(vix_data.index.date >= start) & (vix_data.index.date <= end)]
    log.info("[2] VIX: %d observaciones en [%s, %s].", len(vix_data), start, end)

    # ── 3. yield_spread_10y3m (FRED GS10, TB3MS) ─────────────────────────────
    log.info("[3] Descargando GS10/TB3MS de FRED (fetch_start=%s) …", start)
    with patch.object(_ingestion_mod, "get_run_logger", _stub_get_run_logger):
        macro_data = _fetch_with_retries(
            lambda: fetch_macro_data.fn(
                last_dates=fabricated_last_dates,
                fred_series=_FRED_YIELD_SERIES,
            ),
            "GS10/TB3MS",
        )
    if macro_data.empty:
        log.error(
            "FRED devolvió VACÍO para GS10/TB3MS en el rango solicitado "
            "(fetch_start=%s). NO se continúa con un resultado parcial "
            "silencioso.",
            start,
        )
        return 3
    log.info("[3] GS10/TB3MS: %d filas.", len(macro_data))

    # ── 4. FEDFUNDS (FRED) — probe de disponibilidad ────────────────────────
    # _fetch_fedfunds acepta rango explícito directamente — no hace falta
    # fabricar last_dates para esta serie (a diferencia de VIX/yield_spread).
    log.info("[4] Descargando FEDFUNDS de FRED …")
    fedfunds_probe = _fetch_with_retries(
        lambda: _fetch_fedfunds(date(2000, 1, 1), end), "FEDFUNDS",
    )
    if fedfunds_probe is None or fedfunds_probe.empty:
        log.error(
            "FRED devolvió VACÍO/falló para FEDFUNDS. NO se continúa con un "
            "resultado parcial silencioso."
        )
        return 3
    log.info("[4] FEDFUNDS: %d observaciones mensuales.", len(fedfunds_probe))

    # ── 5. Recalcular las columnas objetivo reutilizando las tasks reales ───
    log.info("[5] Recalculando vix_sentiment, vix-derived, yield_spread, fed_funds_*, fear_greed_proxy …")
    repaired_df = _run_repair_pipeline(base_df, ticker, args.db_url, vix_data, macro_data)
    after = repaired_df[TARGET_COLUMNS].copy()

    # Fechas candidatas: intersección entre lo cargado de BD y lo recalculado
    # (por construcción son las mismas — base_df.index nunca se reduce).
    target_dates = before.index

    diff = _build_diff(before, after.reindex(target_dates))

    # ── 6. Resumen: NaN antes / NaN después, por columna ─────────────────────
    log.info("=" * 70)
    log.info("RESUMEN — NaN por columna (antes → después)")
    log.info("=" * 70)
    for col in TARGET_COLUMNS:
        n_before = int(before[col].isna().sum())
        n_after  = int(after.reindex(target_dates)[col].isna().sum())
        log.info("  %-22s: %4d NaN antes  →  %4d NaN después  (%d filas)",
                  col, n_before, n_after, len(target_dates))
    log.info("=" * 70)
    log.info("Celdas con cambio detectado: %d", len(diff))

    if diff.empty:
        log.info("Nada que reparar en [%s, %s] — todos los valores ya coinciden.", start, end)
        return 0

    if args.dry_run:
        log.info("DRY RUN — no se escribe nada en BD.")
        sample = diff.head(5)
        log.info("Muestra (hasta 5 celdas):")
        for _, row in sample.iterrows():
            log.info(
                "    %s | %-22s | BD actual = %s | valor nuevo = %s",
                row["date"], row["column"], row["valor_bd"], row["valor_nuevo"],
            )
        log.info("Total de filas que se reparían: %d", diff["date"].nunique())
        return 0

    # ── 7. Escribir (UPDATE restringido a TARGET_COLUMNS) ────────────────────
    try:
        n_written = _update_targeted(engine, ticker, after, target_dates)
    except RuntimeError as exc:
        log.error("%s", exc)
        return 4
    log.info("[7] UPDATE completado: %d filas tocadas en market_features.", n_written)
    log.info("Filas reparadas (con al menos un cambio real): %d", diff["date"].nunique())

    return 0


if __name__ == "__main__":
    sys.exit(main())
