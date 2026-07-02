"""
scripts/snapshot_backtest_baseline.py
======================================
Genera el snapshot de métricas de backtest con los parámetros LEGACY
(antes de integrar el modelo de costes configurables de Prompt C).

Este snapshot captura los resultados del backtest con los parámetros de costes
tal como estaban en producción antes de la refactorización. El sistema legacy
tenía una INCONSISTENCIA documentada: la constante del motor (TRANSACTION_COST_RATE
= 0.0001 = 1 bp) divergía del default del schema de API (transaction_cost=0.001
= 10 bps). Este hallazgo es académicamente relevante y se preserva en el JSON.

Sirve como referencia inmutable para la memoria del TFG, donde se cuantifica
el sesgo de los backtests con costes no documentados vs los nuevos resultados
con costes configurables y documentados.

Generado: 2026-06-01
No regenerar: este fichero es inmutable. Para resultados actualizados con
costes configurables, usar los endpoints /api/v1/backtest/run con los parámetros
commission_bps y slippage_bps, o la pestaña /predecir del frontend.

Uso:
    cd /home/stair/TFG/version_final
    python scripts/snapshot_backtest_baseline.py

Salida:
    docs/reports/backtest_legacy_baseline_YYYYMMDD.json
"""

from __future__ import annotations

import json
import logging
import math
import os
import sys
from datetime import date, datetime

# ── Añadir raíz del proyecto al path ─────────────────────────────────────────
_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, _ROOT)

import pandas as pd

logging.basicConfig(level=logging.WARNING)
logger = logging.getLogger("snapshot")

# ── Constantes ────────────────────────────────────────────────────────────────
TICKER         = "SPY"
INITIAL_CAPITAL = 100_000.0
BACKTEST_START  = date(2020, 1, 2)
BACKTEST_END    = date(2025, 12, 31)
MODEL_DIR       = os.path.join(_ROOT, "models")
DB_URL          = os.getenv("DATABASE_URL", "postgresql:///market_data")
OUTPUT_DIR      = os.path.join(_ROOT, "docs", "reports")

# ── Costes LEGACY documentados ────────────────────────────────────────────────
# INCONSISTENCIA del sistema anterior a Prompt C:
#   - Engine constant (backtest_engine.py L74): TRANSACTION_COST_RATE = 0.0001 = 1 bp
#   - API schema default (schemas.py): transaction_cost = 0.001 = 10 bps
# El snapshot usa el valor del ENGINE (1 bp) porque es el que se aplica
# si el usuario llama directamente al engine sin pasar por la API.
# Se documenta AMBOS en metadata para transparencia académica.
LEGACY_ENGINE_COST_RATE = 0.0001   # 1 bp — constante del motor
LEGACY_API_COST_RATE    = 0.001    # 10 bps — default del schema API


# ── Combos a capturar ─────────────────────────────────────────────────────────
COMBOS = [
    # (granularity, horizon_dias, model_name_or_None)
    # None = get_best_model elige el mejor por directional_acc
    ("daily",   1,  None),
    ("daily",   5,  None),
    ("daily",  21,  None),
    ("weekly",  1,  None),
    ("weekly",  5,  None),
    ("weekly", 21,  None),
    ("monthly",21,  None),
]


def _safe(v) -> float | None:
    if v is None:
        return None
    try:
        f = float(v)
        return None if math.isnan(f) or math.isinf(f) else round(f, 6)
    except (TypeError, ValueError):
        return None


def _load_prices(db_url: str, ticker: str, start: date, end: date) -> pd.Series:
    from sqlalchemy import create_engine as _sa
    eng = _sa(db_url)
    try:
        df = pd.read_sql(
            """
            SELECT date, adj_close
            FROM public.market_features
            WHERE ticker = %(t)s AND date BETWEEN %(s)s AND %(e)s
            ORDER BY date
            """,
            con=eng,
            params={"t": ticker, "s": str(start), "e": str(end)},
            parse_dates=["date"],
        )
    finally:
        eng.dispose()
    if df.empty:
        raise RuntimeError(f"Sin precios para {ticker} entre {start}–{end}")
    return pd.Series(df["adj_close"].values.astype(float),
                     index=pd.DatetimeIndex(df["date"]), name=ticker)


def _run_combo(granularity: str, horizon: int, model_name_hint: str | None,
               prices: pd.Series, cost_rate: float) -> dict:
    """Ejecuta BuyAndHold + ModelSignal para un combo dado."""
    from data_pipeline.backtest.backtest_engine import run_backtest
    from data_pipeline.backtest.strategies import BuyAndHoldStrategy, ModelSignalStrategy
    from data_pipeline.ml.ml_contract import load_feature_matrix
    from data_pipeline.ml.serialization import get_best_model

    results: dict = {}

    # ── Buy & Hold baseline ───────────────────────────────────────────────────
    try:
        bh = run_backtest(
            prices=prices,
            strategy=BuyAndHoldStrategy(),
            initial_capital=INITIAL_CAPITAL,
            transaction_cost_rate=cost_rate,
            ticker=TICKER,
        )
        m = bh.metrics
        results["buy_and_hold"] = {
            "sharpe_ratio":          _safe(m.get("sharpe_ratio")),
            "annualized_return_pct": _safe(m.get("annualized_return_pct")),
            "max_drawdown_pct":      _safe(m.get("max_drawdown_pct")),
            "calmar_ratio":          _safe(m.get("calmar_ratio")),
            "total_costs_eur":       round(bh.total_costs_eur, 4),
            "n_trades":              bh.n_trades,
        }
    except Exception as exc:
        results["buy_and_hold"] = {"error": str(exc)}

    # ── Model Signal ──────────────────────────────────────────────────────────
    try:
        model, meta = get_best_model(
            ticker=TICKER,
            granularity=granularity,
            horizon=horizon,
            model_name=model_name_hint,
            model_dir=MODEL_DIR,
        )
        X, y, dates = load_feature_matrix(
            db_url=DB_URL,
            ticker=TICKER,
            granularity=granularity,
            feature_cols=meta.feature_cols,
            horizon=horizon,
        )
        mask = (dates >= pd.Timestamp(BACKTEST_START)) & (dates <= pd.Timestamp(BACKTEST_END))
        if not mask.any():
            raise RuntimeError("Sin datos en rango")
        X_f = X.loc[mask]
        dates_f = dates[mask]

        task = meta.task_type
        if task == "classification":
            proba = model.predict_proba(X_f)
            preds = pd.Series(proba[:, 1], index=dates_f)
            strategy = ModelSignalStrategy(task_type="classification",
                                           buy_threshold=0.55, sell_threshold=0.45)
        else:
            preds = pd.Series(model.predict(X_f).astype(float), index=dates_f)
            strategy = ModelSignalStrategy(task_type="regression",
                                           buy_threshold=0.001, sell_threshold=-0.001)

        ms = run_backtest(
            prices=prices,
            strategy=strategy,
            initial_capital=INITIAL_CAPITAL,
            transaction_cost_rate=cost_rate,
            predicted_returns=preds,
            ticker=TICKER,
        )
        m2 = ms.metrics
        results["model_signal"] = {
            "model_name":            meta.model_name,
            "task_type":             task,
            "directional_acc":       _safe(meta.directional_acc),
            "sharpe_ratio":          _safe(m2.get("sharpe_ratio")),
            "annualized_return_pct": _safe(m2.get("annualized_return_pct")),
            "max_drawdown_pct":      _safe(m2.get("max_drawdown_pct")),
            "calmar_ratio":          _safe(m2.get("calmar_ratio")),
            "total_costs_eur":       round(ms.total_costs_eur, 4),
            "n_trades":              ms.n_trades,
        }
    except Exception as exc:
        results["model_signal"] = {"error": str(exc)}

    return results


def main() -> None:
    today_str = date.today().strftime("%Y%m%d")
    out_path  = os.path.join(OUTPUT_DIR, f"backtest_legacy_baseline_{today_str}.json")

    # ── Inmutabilidad: no sobrescribir ────────────────────────────────────────
    if os.path.exists(out_path):
        print(f"[SKIP] Ya existe: {out_path}")
        print("  Este fichero es inmutable. No se regenera.")
        sys.exit(0)

    os.makedirs(OUTPUT_DIR, exist_ok=True)
    print(f"[INFO] Cargando precios {TICKER} {BACKTEST_START}–{BACKTEST_END}…")
    prices = _load_prices(DB_URL, TICKER, BACKTEST_START, BACKTEST_END)
    print(f"[INFO] {len(prices)} días de precios cargados.")

    payload: dict = {
        "metadata": {
            "generated_at":      datetime.utcnow().isoformat() + "Z",
            "generated_by":      "scripts/snapshot_backtest_baseline.py",
            "purpose":           (
                "Snapshot LEGACY (pre-Prompt-C). Sistema anterior a la integración "
                "de costes configurables. Documenta la inconsistencia de costes "
                "entre el engine (1 bp) y el API schema (10 bps)."
            ),
            "ticker":            TICKER,
            "backtest_start":    str(BACKTEST_START),
            "backtest_end":      str(BACKTEST_END),
            "initial_capital":   INITIAL_CAPITAL,
            "legacy_cost_inconsistency": {
                "description": (
                    "El sistema legacy tenía costes no documentados e inconsistentes. "
                    "La constante del motor usaba 1 bp (TRANSACTION_COST_RATE=0.0001), "
                    "pero el schema de API usaba 10 bps como default (transaction_cost=0.001). "
                    "Este snapshot usa el valor del ENGINE para capturar el comportamiento "
                    "base del motor. El hallazgo se preserva para la memoria del TFG."
                ),
                "legacy_engine_cost_bps":  1.0,
                "legacy_api_default_bps":  10.0,
                "source_engine_default":   "backtest_engine.py:74 TRANSACTION_COST_RATE=0.0001",
                "source_api_default":      "api/schemas.py:493 transaction_cost=0.001",
                "snapshot_uses":           "engine_default (1 bp)",
            },
            "legacy_commission_bps_active": 1.0,
            "legacy_slippage_bps_active":   0.0,
            "note_slippage": (
                "El sistema legacy no separaba commission de slippage. "
                "El TRANSACTION_COST_RATE=0.0001 era una tasa unificada sin desglose."
            ),
        },
        "results": {},
    }

    header_lines = [
        "=" * 70,
        "BACKTEST LEGACY BASELINE — SPY",
        f"Costes engine: {LEGACY_ENGINE_COST_RATE*10000:.1f} bps  |  "
        f"Costes API default: {LEGACY_API_COST_RATE*10000:.0f} bps (inconsistencia)",
        "=" * 70,
    ]
    print("\n".join(header_lines))

    for granularity, horizon, hint in COMBOS:
        key = f"{granularity}_h{horizon}"
        print(f"\n[COMBO] {key}…", end=" ", flush=True)
        try:
            combo_result = _run_combo(
                granularity=granularity,
                horizon=horizon,
                model_name_hint=hint,
                prices=prices,
                cost_rate=LEGACY_ENGINE_COST_RATE,
            )
            payload["results"][key] = combo_result
            bh  = combo_result.get("buy_and_hold", {})
            ms  = combo_result.get("model_signal", {})
            bh_s = bh.get("sharpe_ratio", "ERR")
            ms_s = ms.get("sharpe_ratio", ms.get("error", "ERR"))
            print(f"BH Sharpe={bh_s}  |  MS Sharpe={ms_s}")
        except Exception as exc:
            payload["results"][key] = {"error": str(exc)}
            print(f"ERROR: {exc}")

    # ── Guardar JSON ──────────────────────────────────────────────────────────
    with open(out_path, "w", encoding="utf-8") as fh:
        json.dump(payload, fh, indent=2, ensure_ascii=False)

    print(f"\n[OK] Snapshot guardado en: {out_path}")
    print("\nResumen de resultados:")
    print("-" * 50)
    for key, v in payload["results"].items():
        bh  = v.get("buy_and_hold", {})
        ms  = v.get("model_signal", {})
        print(f"  {key:20s}  BH_Sharpe={str(bh.get('sharpe_ratio','?')):>8}  "
              f"MS_Sharpe={str(ms.get('sharpe_ratio','?')):>8}  "
              f"MS_model={ms.get('model_name','?')}")


if __name__ == "__main__":
    main()
