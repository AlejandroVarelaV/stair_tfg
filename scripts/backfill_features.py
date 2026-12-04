"""
scripts/backfill_features.py
============================

Backfill retroactivo de TODAS las features derivadas (migraciones 005-014)
sobre las filas existentes en market_features. NO re-descarga OHLCV.

Uso:
    source venv/bin/activate
    export $(grep -v '^#' .env | xargs)
    python -m scripts.backfill_features --db-url "postgresql:///market_data" --ticker SPY

    # Probar sin persistir:
    python -m scripts.backfill_features --db-url "postgresql:///market_data" --ticker SPY --dry-run

Pasos:
    1.  Validar FRED_API_KEY en env (falla ruidosamente si falta).
    2.  Cargar todas las filas de market_features para el ticker desde BD.
    3.  Descargar VIX completo de FRED y rellenar nulls (sin sobrescribir existentes).
    4.  Recalcular vix_sentiment sobre la serie completa.
    5.  Recalcular technicals + estacionales (generate_features, STEP 5-7).
    6.  Recalcular VIX-derived features (compute_vix_features).
    7.  Recalcular macro features FEDFUNDS/TLT/GLD (compute_macro_features).
       AVISO: TLT/GLD solo tienen ~450 días de historia en yfinance → tlt_return_21d
       y gld_close_norm quedarán NULL para fechas anteriores a ~18 meses atrás.
    8.  Descargar EPU y calcular fear_greed_proxy.
    9.  UPSERT con protección de columnas sensibles:
        vix_close, news_sentiment_score, news_article_count → COALESCE (no sobrescribir).
        Resto de feature columns → EXCLUDED (siempre actualizar).
    10. Imprimir resumen de cobertura por columna.

Limitaciones conocidas:
    - gld_close_norm y tlt_return_21d: yfinance solo entrega ~450 días calendario
      de historia para TLT y GLD. Los valores anteriores a esa ventana quedan NULL.
      Alternativa futura: cargar TLT/GLD desde la BD si se añaden como tickers separados.
    - vix_sentiment en las primeras 30 filas: NULL por período de calentamiento del
      rolling 252d con min_periods=30 (comportamiento correcto, mismo que pipeline).
    - EPU: si policyuncertainty.com está caído, epu_normalized queda NULL.
"""

from __future__ import annotations

import argparse
import logging
import os
import sys
from datetime import date, timedelta
from unittest.mock import patch

import pandas as pd
from fredapi import Fred
from sqlalchemy import create_engine, text

# ── Importar los módulos de tasks ANTES de parchear, para que Python
#    registre sus namespaces y los parches sean efectivos. ─────────────────────
import data_pipeline.tasks.features as _feat_mod
import data_pipeline.tasks.macro_features as _macro_mod

from data_pipeline.tasks.features import generate_features
from data_pipeline.tasks.macro_features import compute_vix_features, compute_macro_features
from data_pipeline.tasks.advanced_sentiment import (
    fetch_epu_data,
    merge_epu_into_featured,
    compute_fear_greed_proxy,
)
from data_pipeline.tasks.storage import all_cols

# ── Loggers ───────────────────────────────────────────────────────────────────
log = logging.getLogger("backfill")

# Stub que devuelve un logger estándar en lugar de get_run_logger de Prefect.
# Las tasks usan get_run_logger() que lanza MissingContextError fuera de un flow;
# este stub lo sustituye para poder llamar task.fn() sin contexto Prefect.
_task_log = logging.getLogger("backfill.tasks")


def _stub_get_run_logger():
    return _task_log


# ── Constantes ────────────────────────────────────────────────────────────────
_WINDOWS = [5, 10, 21, 63, 126, 252]

# Columnas protegidas: si ya tienen valor en BD no se sobrescriben.
# Las tres de LM están aquí porque _load_from_db no las carga (no forman
# parte de su SELECT) y este script tampoco las recalcula (no importa nada
# de lm_sentiment.py) — sin COALESCE llegan a out[col]=None en _upsert_backfill
# y el UPSERT las pone a NULL, borrando lo que ya había en BD (ver incidente
# 2026-08-17: 1722 valores puestos a NULL en producción).
_PROTECTED_COLS = {
    "vix_close", "news_sentiment_score", "news_article_count",
    "news_lm_pos_ratio", "news_lm_neg_ratio", "news_lm_polarity",
}

# Columnas de VIX sentiment (mismo algoritmo que merge_sentiment en sentiment.py)
_VIX_SENTIMENT_WINDOW = 252
_VIX_SENTIMENT_CLAMP = 3.0


# =============================================================================
# Helpers
# =============================================================================

def _load_from_db(engine, ticker: str) -> pd.DataFrame:
    """Carga todas las filas de market_features para el ticker dado."""
    df = pd.read_sql(
        text("""
            SELECT date, open, high, low, close, adj_close, volume,
                   dividend_amount, split_coefficient,
                   yield_spread_10y3m, target_direction,
                   vix_close, vix_sentiment,
                   news_sentiment_score, news_article_count
            FROM public.market_features
            WHERE ticker = :ticker
            ORDER BY date ASC
        """),
        engine,
        params={"ticker": ticker},
        parse_dates=["date"],
    )
    df = df.set_index("date")
    df.index = pd.to_datetime(df.index)
    df.index.name = "date"
    return df


def _download_vix_full(fred_api_key: str, start: str, end: str) -> pd.DataFrame:
    """Descarga la serie VIXCLS completa de FRED para el rango dado."""
    fred = Fred(api_key=fred_api_key)
    try:
        data = fred.get_series("VIXCLS", observation_start=start, observation_end=end)
    except Exception as exc:
        raise RuntimeError(f"FRED VIXCLS fetch failed: {exc}") from exc
    data.index = pd.to_datetime(data.index).normalize()
    data.name = "vix_close"
    df = data.to_frame()
    df.index.name = "date"
    return df


def _compute_vix_sentiment(vix_close: pd.Series) -> pd.Series:
    """
    Replica la lógica de merge_sentiment en sentiment.py para calcular vix_sentiment.
    z-score rodante de 252 días, invertido, recortado a [-3, +3].
    Período de calentamiento (primeros ~30 días): NULL.
    """
    rolling_mean = vix_close.rolling(_VIX_SENTIMENT_WINDOW, min_periods=30).mean()
    rolling_std  = vix_close.rolling(_VIX_SENTIMENT_WINDOW, min_periods=30).std()
    vix_z = -(vix_close - rolling_mean) / rolling_std
    # Donde std==0 el z-score es 0; los NaN del calentamiento se preservan.
    vix_z = vix_z.where(rolling_std.ne(0), 0.0)
    return vix_z.clip(-_VIX_SENTIMENT_CLAMP, _VIX_SENTIMENT_CLAMP)


def _upsert_backfill(
    df: pd.DataFrame,
    ticker: str,
    engine,
    dry_run: bool,
) -> int:
    """
    UPSERT con protección selectiva de columnas.

    - vix_close, news_sentiment_score, news_article_count:
        COALESCE(market_features.<col>, EXCLUDED.<col>)
        → preserva el valor existente si no es NULL.
    - Resto de columnas de features: EXCLUDED.<col> → siempre actualiza.
    - Columnas de primary key (ticker, date): nunca modificadas en UPDATE.
    """
    out = df.copy()
    out["ticker"] = ticker

    if isinstance(out.index, pd.DatetimeIndex):
        out = out.reset_index()

    for col in all_cols:
        if col not in out.columns:
            out[col] = None

    out = out[all_cols]
    records = out.where(pd.notnull(out), None).to_dict("records")

    cols_sql   = ", ".join(all_cols)
    params_sql = ", ".join(f":{c}" for c in all_cols)

    update_parts = []
    for c in all_cols:
        if c in ("ticker", "date"):
            continue
        if c in _PROTECTED_COLS:
            update_parts.append(
                f"{c} = COALESCE(market_features.{c}, EXCLUDED.{c})"
            )
        else:
            update_parts.append(f"{c} = EXCLUDED.{c}")

    update_sql = ",\n                    ".join(update_parts)

    upsert_sql = text(f"""
        INSERT INTO public.market_features ({cols_sql})
        VALUES ({params_sql})
        ON CONFLICT (ticker, date) DO UPDATE SET
            {update_sql}
    """)

    if dry_run:
        log.warning("DRY RUN — UPSERT omitido. Filas listas: %d", len(records))
        return len(records)

    with engine.begin() as conn:
        conn.execute(upsert_sql, records)

    return len(records)


def _print_summary(df: pd.DataFrame, total: int) -> None:
    """Imprime cobertura (non-null count) de las columnas clave."""
    log.info("=" * 65)
    log.info("RESUMEN — cobertura de columnas")
    log.info("=" * 65)
    cols_check = [
        ("mom_1m",            "technicals"),
        ("rsi_14",            "technicals"),
        ("macd_histogram",    "technicals"),
        ("is_bull_regime",    "technicals"),
        ("vol_zscore",        "technicals"),
        ("vix_close",         "vix-raw"),
        ("vix_sentiment",     "vix-raw"),
        ("vix_level",         "vix-derived"),
        ("vix_above_20",      "vix-derived"),
        ("vix_ratio_6m",      "vix-derived"),
        ("fed_funds_rate",    "macro"),
        ("tlt_return_21d",    "macro"),
        ("gld_close_norm",    "macro (limited history)"),
        ("epu_normalized",    "advanced-sentiment"),
        ("fear_greed_proxy",  "advanced-sentiment"),
        ("is_january",        "seasonal"),
        ("target_direction",  "ml-target"),
    ]
    for col, grupo in cols_check:
        if col in df.columns:
            n    = int(df[col].notna().sum())
            pct  = 100.0 * n / total if total > 0 else 0.0
            flag = "✓" if pct >= 95 else ("~" if pct >= 50 else "✗")
            log.info(
                "  %s %-28s: %5d / %d  (%5.1f%%)  [%s]",
                flag, col, n, total, pct, grupo,
            )
    log.info("=" * 65)


# =============================================================================
# Entry point
# =============================================================================

def main() -> int:
    parser = argparse.ArgumentParser(
        description="Backfill retroactivo de features ML (migraciones 005-014)"
    )
    parser.add_argument("--db-url", required=True, help="SQLAlchemy connection URL")
    parser.add_argument("--ticker", default="SPY", help="Ticker a procesar (default: SPY)")
    parser.add_argument(
        "--dry-run", action="store_true",
        help="Calcula todo pero no persiste cambios en BD",
    )
    args = parser.parse_args()

    # ── 1. Validar FRED_API_KEY ───────────────────────────────────────────────
    fred_api_key = os.environ.get("FRED_API_KEY")
    if not fred_api_key:
        print("ERROR: FRED_API_KEY no está en env. Ejecuta:", file=sys.stderr)
        print("  export $(grep -v '^#' .env | xargs)", file=sys.stderr)
        print("O bien: export FRED_API_KEY=<tu_clave>", file=sys.stderr)
        return 1

    # basicConfig es no-op si Prefect ya configuró el root logger (lo hace al importar).
    # Configuramos el logger 'backfill' directamente con su propio handler.
    _fmt = logging.Formatter("%(asctime)s | %(levelname)-7s | %(name)s | %(message)s")
    _handler = logging.StreamHandler(sys.stdout)
    _handler.setFormatter(_fmt)
    log.addHandler(_handler)
    log.setLevel(logging.INFO)
    log.propagate = False  # evitar duplicados si el root logger también tiene handler

    log.info("=" * 65)
    log.info("BACKFILL FEATURES — ticker=%s | dry_run=%s", args.ticker, args.dry_run)
    log.info("=" * 65)

    engine = create_engine(args.db_url, pool_pre_ping=True)

    # ── 2. Cargar TODAS las filas desde BD ────────────────────────────────────
    log.info("[2] Cargando market_features para ticker=%s …", args.ticker)
    df = _load_from_db(engine, args.ticker)
    total_rows = len(df)

    if total_rows == 0:
        log.error("No hay filas en market_features para ticker=%s. Aborta.", args.ticker)
        return 1

    log.info(
        "[2] %d filas cargadas | %s → %s",
        total_rows, df.index.min().date(), df.index.max().date(),
    )

    start_date = str(df.index.min().date())
    end_date   = date.today().isoformat()

    # ── 3. VIX: rellenar nulls desde FRED ────────────────────────────────────
    n_vix_null_before = int(df["vix_close"].isna().sum())
    log.info(
        "[3] VIX nulos antes de merge: %d / %d | Descargando VIXCLS de FRED …",
        n_vix_null_before, total_rows,
    )

    try:
        vix_full = _download_vix_full(fred_api_key, start_date, end_date)
        log.info(
            "[3] VIX descargado: %d obs, %d non-null",
            len(vix_full), int(vix_full["vix_close"].notna().sum()),
        )
        # Solo rellena donde ya hay NULL — no sobrescribe valores existentes.
        df["vix_close"] = df["vix_close"].combine_first(
            vix_full["vix_close"].reindex(df.index)
        )
        n_vix_after = int(df["vix_close"].notna().sum())
        log.info(
            "[3] VIX tras merge: %d / %d non-null (rellenados %d nulls)",
            n_vix_after, total_rows, n_vix_after - (total_rows - n_vix_null_before),
        )
    except RuntimeError as exc:
        log.warning("[3] VIX fetch falló (%s). Continuando con los valores existentes.", exc)

    # ── 4. Recalcular vix_sentiment en serie completa ─────────────────────────
    log.info("[4] Recalculando vix_sentiment (rolling z-score 252d) …")
    df["vix_sentiment"] = _compute_vix_sentiment(df["vix_close"])
    log.info(
        "[4] vix_sentiment: %d / %d non-null",
        int(df["vix_sentiment"].notna().sum()), total_rows,
    )

    # ── 5–6. generate_features: technicals + estacionales ────────────────────
    log.info(
        "[5] generate_features (adj_close, returns, vol, momentum, MACD, RSI, "
        "SMA, Bollinger, seasonals) …"
    )
    # clean_market_data con DatetimeIndex (generate_features lo requiere).
    # rolling_context={} → toda la historia está en df, no se necesita contexto.
    clean_market_data = {args.ticker: df}

    with patch.object(_feat_mod, "get_run_logger", _stub_get_run_logger):
        featured_data = generate_features.fn(
            clean_market_data=clean_market_data,
            rolling_context={},
            windows=_WINDOWS,
        )

    log.info(
        "[5] generate_features OK | columnas: %d",
        len(featured_data[args.ticker].columns),
    )

    # ── 7. compute_vix_features: vix_level, vix_above_20/30, ratio, change ───
    log.info("[6] compute_vix_features (VIX-derived features) …")
    # La función carga 300 filas de contexto desde BD; al hacer concat+dedup(keep='last')
    # con nuestros 6623 filas, los valores de nuestro df siempre ganan.
    with patch.object(_macro_mod, "get_run_logger", _stub_get_run_logger):
        featured_data = compute_vix_features.fn(
            featured_data=featured_data,
            db_url=args.db_url,
        )
    log.info("[6] compute_vix_features OK")

    # ── 8. compute_macro_features: FEDFUNDS, TLT, GLD ────────────────────────
    log.info("[7] compute_macro_features (FEDFUNDS desde FRED, TLT/GLD desde yfinance) …")
    log.info(
        "[7] AVISO: TLT/GLD solo tienen ~450 días de historia → "
        "tlt_return_21d y gld_close_norm serán NULL antes de %s",
        str(date.today() - timedelta(days=450)),
    )
    with patch.object(_macro_mod, "get_run_logger", _stub_get_run_logger):
        featured_data = compute_macro_features.fn(featured_data=featured_data)
    log.info("[7] compute_macro_features OK")

    # ── 9. EPU + Fear & Greed proxy ───────────────────────────────────────────
    log.info("[8] fetch_epu_data (policyuncertainty.com) …")
    try:
        epu_data = fetch_epu_data.fn()
        log.info(
            "[8] EPU OK: %d filas diarias | non-null: %d",
            len(epu_data),
            int(epu_data["epu_normalized"].notna().sum()) if not epu_data.empty else 0,
        )
    except Exception as exc:
        log.warning("[8] fetch_epu_data falló (%s) — epu_normalized será NULL.", exc)
        epu_data = pd.DataFrame(columns=["epu_normalized"])

    featured_data = merge_epu_into_featured.fn(
        featured_data=featured_data,
        epu_data=epu_data,
    )
    log.info("[8] merge_epu_into_featured OK")

    log.info("[8] compute_fear_greed_proxy …")
    featured_data = compute_fear_greed_proxy.fn(featured_data=featured_data)
    log.info("[8] compute_fear_greed_proxy OK")

    # ── 10. UPSERT ────────────────────────────────────────────────────────────
    df_result = featured_data[args.ticker]
    log.info(
        "[9] UPSERT de %d filas para ticker=%s (dry_run=%s) …",
        len(df_result), args.ticker, args.dry_run,
    )

    try:
        n_upserted = _upsert_backfill(df_result, args.ticker, engine, args.dry_run)
        log.info("[9] UPSERT completado: %d filas procesadas", n_upserted)
    finally:
        engine.dispose()

    # ── 11. Resumen ───────────────────────────────────────────────────────────
    _print_summary(df_result, total_rows)

    if args.dry_run:
        log.info("DRY RUN completado — BD sin cambios.")
    else:
        log.info(
            "Backfill completado. Verifica con:\n"
            "  sudo -u postgres psql -d market_data -c \"\n"
            "    SELECT COUNT(*) AS total, COUNT(mom_1m) AS with_mom_1m,\n"
            "           COUNT(rsi_14) AS with_rsi, COUNT(macd_histogram) AS with_macd,\n"
            "           COUNT(vix_above_20) AS with_vix_above_20,\n"
            "           COUNT(fed_funds_rate) AS with_fed,\n"
            "           COUNT(tlt_return_21d) AS with_tlt,\n"
            "           COUNT(epu_normalized) AS with_epu,\n"
            "           COUNT(fear_greed_proxy) AS with_fg,\n"
            "           COUNT(is_january) AS with_january\n"
            "    FROM market_features WHERE ticker = 'SPY';\n"
            "  \""
        )

    return 0


if __name__ == "__main__":
    sys.exit(main())
