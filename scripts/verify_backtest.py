"""
scripts/verify_backtest.py
===========================
Verificación dura del simulador de backtest contra el ENDPOINT real
(POST /api/v1/backtest/run), en 3 lotes + oráculo Buy&Hold.

USO:
    export DATABASE_URL=...
    uvicorn api.main:app --host 127.0.0.1 --port 8123 &
    python scripts/verify_backtest.py

No modifica nada (BD ni ficheros). Solo lee (psql) y hace peticiones HTTP
GET/POST de solo-simulación contra el endpoint local.

LOTES:
  1. Cobertura total: buy_and_hold + mean_reversion + los 80 slots
     desplegados (10 model_name x 8 combos granularidad/horizonte),
     config fija por defecto.
  2. Combinatorio dirigido: xgboost / xgboost_clf / stacking_clf cruzando
     sizing x allow_short x force_liquidation x tax_regime x coste x DCA
     (muestreo, no cartesiano completo).
  3. Frontera: barrido de umbral de clasificador (el fix), fecha
     pre-2000, ventana de 1 día, capital extremo, mean_reversion con
     3 filtros, corto en clasificador.

ORÁCULO B&H:
  Para buy_and_hold, replica el cálculo con las funciones puras
  (TransactionCostModel.apply + TaxCalculator.compute_tax_due) fuera
  del motor y compara contra la respuesta del endpoint.
"""

from __future__ import annotations

import itertools
import json
import os
import sys
from dataclasses import dataclass, field
from datetime import date
from typing import Any, Dict, List, Optional, Tuple

# Permite `python scripts/verify_backtest.py` desde cualquier cwd sin
# depender de PYTHONPATH: el oráculo importa data_pipeline.backtest.tax
# y data_pipeline.backtest.transaction_costs directamente (funciones puras
# del motor), y esos paquetes viven en la raíz del repo, no en scripts/.
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import pandas as pd
import psycopg2
import requests

BASE_URL = os.getenv("BACKTEST_BASE_URL", "http://127.0.0.1:8123")
ENDPOINT = f"{BASE_URL}/api/v1/backtest/run"
DATABASE_URL = os.getenv("DATABASE_URL")
if not DATABASE_URL:
    print("ERROR: exporta DATABASE_URL antes de correr este script.", file=sys.stderr)
    sys.exit(1)

# POST /api/v1/backtest/run exige Depends(get_verified_user) desde la tanda
# backend 1 (auth + cuota + concurrencia) -- sin un token de un usuario
# verificado, toda llamada de este script recibiría 401. VERIFY_BEARER_TOKEN
# se pasa tal cual como header Authorization: Bearer <token> en cada
# request; fallo claro (exit 1) si falta, en vez de dejar que las 100+
# llamadas del script fallen una a una con 401 sin explicación.
VERIFY_BEARER_TOKEN = os.getenv("VERIFY_BEARER_TOKEN")
if not VERIFY_BEARER_TOKEN:
    print(
        "ERROR: exporta VERIFY_BEARER_TOKEN (JWT de un usuario verificado) "
        "antes de correr este script -- POST /backtest/run requiere "
        "autenticación desde la tanda backend 1 y todas las llamadas "
        "recibirían 401 sin él.",
        file=sys.stderr,
    )
    sys.exit(1)

AUTH_HEADERS = {"Authorization": f"Bearer {VERIFY_BEARER_TOKEN}"}

TICKER = "SPY"
DEFAULT_START = "2005-01-03"
DEFAULT_END   = "2020-01-02"


# =========================================================================== #
# Resultado de una ejecución individual                                       #
# =========================================================================== #


@dataclass
class CheckResult:
    lote:     str
    label:    str
    payload:  Dict[str, Any]
    ok:       bool
    status_code: Optional[int] = None
    error:    str = ""
    response: Optional[Dict[str, Any]] = None


RESULTS: List[CheckResult] = []


def record(r: CheckResult) -> CheckResult:
    RESULTS.append(r)
    tag = "OK  " if r.ok else "FAIL"
    print(f"[{tag}] {r.lote:8s} | {r.label}" + ("" if r.ok else f"  -> {r.error}"))
    return r


# =========================================================================== #
# Inventario servible (BD)                                                    #
# =========================================================================== #


def get_deployed_slots() -> List[Tuple[str, str, str, int]]:
    """(model_name, task_type, granularity, horizon) para is_deployed=TRUE."""
    with psycopg2.connect(DATABASE_URL) as conn:
        with conn.cursor() as cur:
            cur.execute(
                """
                SELECT model_name, task_type, granularity, horizon
                FROM public.model_runs
                WHERE is_deployed = TRUE
                ORDER BY model_name, granularity, horizon;
                """
            )
            return cur.fetchall()


def get_price_series(ticker: str, start: str, end: str) -> pd.Series:
    """Precios ajustados directamente de market_features (para el oráculo)."""
    with psycopg2.connect(DATABASE_URL) as conn:
        df = pd.read_sql(
            """
            SELECT date, adj_close FROM public.market_features
            WHERE ticker = %(ticker)s AND date BETWEEN %(start)s AND %(end)s
            ORDER BY date ASC
            """,
            con=conn,
            params={"ticker": ticker, "start": start, "end": end},
            parse_dates=["date"],
        )
    return pd.Series(df["adj_close"].values, index=pd.DatetimeIndex(df["date"]))


# =========================================================================== #
# HTTP helper                                                                  #
# =========================================================================== #


def call_backtest(payload: Dict[str, Any]) -> requests.Response:
    return requests.post(ENDPOINT, json=payload, headers=AUTH_HEADERS, timeout=60)


def base_payload(**overrides) -> Dict[str, Any]:
    payload = {
        "ticker": TICKER,
        "granularity": "daily",
        "horizon": 1,
        "start_date": DEFAULT_START,
        "end_date": DEFAULT_END,
        "initial_capital": 10_000.0,
        "strategy_name": "buy_and_hold",
        "sizing_method": "full",
        "allow_short": False,
        "force_liquidation": True,
        "tax_regime": "irpf_individual",
    }
    payload.update(overrides)
    return payload


# =========================================================================== #
# Estructura sana + invariantes de negocio                                    #
# =========================================================================== #

# sortino_ratio es la única excepción documentada: metrics.py:364 puede
# devolver NaN sin sanear cuando downside_std=0. El resto de floats de la
# respuesta pasan por _safe_float() en el router y nunca deberían ser NaN.
_ALLOWED_NAN_FIELDS = {"sortino_ratio"}

_REQUIRED_TOP_FIELDS = [
    "ticker", "model_name", "strategy_name", "granularity", "horizon",
    "start_date", "end_date", "metrics", "equity_curve", "n_points",
    "n_trades", "tax_regime", "gross_gain_eur", "gross_loss_eur",
    "net_gain_before_tax", "tax_due_eur", "effective_tax_rate",
    "net_gain_after_tax", "total_contributed_eur", "n_contributions",
]

_REQUIRED_METRICS_FIELDS = [
    "total_return", "annualized_return", "sharpe_ratio", "max_drawdown",
    "win_rate", "n_trades", "final_capital", "benchmark_return", "alpha",
]


def _is_nan(v: Any) -> bool:
    try:
        return isinstance(v, float) and v != v
    except Exception:
        return False


def check_structure_sound(resp: Dict[str, Any], had_contributions: bool) -> List[str]:
    """Devuelve lista de errores (vacía = estructura sana)."""
    errors: List[str] = []

    for f in _REQUIRED_TOP_FIELDS:
        if f not in resp:
            errors.append(f"falta campo top-level '{f}'")
    if errors:
        return errors  # sin más campos no tiene sentido seguir

    metrics = resp["metrics"]
    for f in _REQUIRED_METRICS_FIELDS:
        if f not in metrics:
            errors.append(f"falta metrics.{f}")
    for f, v in metrics.items():
        if _is_nan(v) and f not in _ALLOWED_NAN_FIELDS:
            errors.append(f"metrics.{f} es NaN (no permitido)")

    if not isinstance(resp["equity_curve"], list) or len(resp["equity_curve"]) == 0:
        errors.append("equity_curve vacía o no es lista")
    else:
        for pt in resp["equity_curve"][:3] + resp["equity_curve"][-3:]:
            for f in ("date", "portfolio_value", "benchmark_value"):
                if f not in pt:
                    errors.append(f"equity_curve point sin campo '{f}'")
                elif _is_nan(pt[f]):
                    errors.append(f"equity_curve.{f} es NaN")

    if metrics.get("final_capital", 0) < 0:
        errors.append(f"final_capital negativo: {metrics.get('final_capital')}")

    if resp["n_trades"] < 0:
        errors.append(f"n_trades negativo: {resp['n_trades']}")

    if resp["n_points"] != len(resp["equity_curve"]):
        errors.append(
            f"n_points ({resp['n_points']}) != len(equity_curve) ({len(resp['equity_curve'])})"
        )

    if not had_contributions:
        if resp.get("ttwrr") is not None:
            errors.append("ttwrr debería ser None sin aportaciones")
        if resp.get("twr") is not None:
            errors.append("twr debería ser None sin aportaciones")
        if resp.get("mwr") is not None:
            errors.append("mwr debería ser None sin aportaciones")

    return errors


def run_and_check(
    lote: str, label: str, payload: Dict[str, Any], expect_status: int = 200
) -> CheckResult:
    had_contrib = bool(
        payload.get("periodic_contribution_amount")
        or payload.get("periodic_contributions")
    )
    try:
        r = call_backtest(payload)
    except Exception as exc:
        return record(CheckResult(lote, label, payload, False, error=f"excepción de red: {exc}"))

    if r.status_code != expect_status:
        return record(CheckResult(
            lote, label, payload, False, status_code=r.status_code,
            error=f"HTTP {r.status_code} (esperado {expect_status}): {r.text[:300]}",
        ))

    if expect_status != 200:
        return record(CheckResult(lote, label, payload, True, status_code=r.status_code))

    try:
        body = r.json()
    except Exception as exc:
        return record(CheckResult(lote, label, payload, False, error=f"JSON inválido: {exc}"))

    errs = check_structure_sound(body, had_contrib)
    if errs:
        return record(CheckResult(
            lote, label, payload, False, status_code=r.status_code,
            error="; ".join(errs), response=body,
        ))
    return record(CheckResult(lote, label, payload, True, status_code=r.status_code, response=body))


# =========================================================================== #
# LOTE 1 — Cobertura total                                                     #
# =========================================================================== #


def lote_1() -> None:
    print("\n=== LOTE 1 — Cobertura total (buy_and_hold + mean_reversion + 80 slots) ===")

    run_and_check("LOTE1", "buy_and_hold", base_payload(strategy_name="buy_and_hold"))
    run_and_check(
        "LOTE1", "mean_reversion (default)",
        base_payload(strategy_name="mean_reversion"),
    )

    slots = get_deployed_slots()
    print(f"  ({len(slots)} slots is_deployed=TRUE encontrados en BD)")
    for model_name, task_type, granularity, horizon in slots:
        label = f"model_signal/{model_name}/{granularity}/h={horizon} ({task_type})"
        run_and_check(
            "LOTE1", label,
            base_payload(
                strategy_name="model_signal",
                model_name=model_name,
                granularity=granularity,
                horizon=horizon,
            ),
        )


# =========================================================================== #
# LOTE 2 — Combinatorio dirigido                                               #
# =========================================================================== #


def lote_2() -> None:
    print("\n=== LOTE 2 — Combinatorio dirigido (xgboost / xgboost_clf / stacking_clf) ===")

    models = [
        ("xgboost", "daily", 1),
        ("xgboost_clf", "daily", 1),
        ("stacking_clf", "daily", 1),
    ]
    sizing_values = ["full", "fraction", "kelly"]
    short_values  = [False, True]
    liq_values    = [True, False]
    tax_values    = ["irpf_individual", "is_pyme", "is_general"]
    cost_values: List[Dict[str, Any]] = [{}, {"broker_preset": "trade_republic"}]
    dca_values    = ["none", "legacy", "tranches"]

    combos = list(itertools.product(sizing_values, short_values, liq_values, dca_values))
    print(f"  ({len(combos)} combos base x {len(models)} modelos = {len(combos)*len(models)} ejecuciones)")

    for model_name, granularity, horizon in models:
        for i, (sizing, short, liq, dca) in enumerate(combos):
            tax  = tax_values[i % len(tax_values)]
            cost = cost_values[i % len(cost_values)]

            overrides: Dict[str, Any] = dict(
                strategy_name="model_signal",
                model_name=model_name,
                granularity=granularity,
                horizon=horizon,
                sizing_method=sizing,
                allow_short=short,
                force_liquidation=liq,
                tax_regime=tax,
                **cost,
            )
            if sizing == "fraction":
                overrides["fixed_fraction"] = 0.5
            if dca == "legacy":
                overrides["periodic_contribution_amount"] = 200.0
                overrides["periodic_contribution_frequency"] = "monthly"
            elif dca == "tranches":
                overrides["periodic_contributions"] = {
                    "tranches": [
                        {"amount": 150.0, "frequency": "monthly"},
                        {"amount": 300.0, "frequency": "quarterly", "start_contribution_n": 6},
                    ]
                }

            label = (
                f"{model_name}|sizing={sizing}|short={short}|liq={liq}"
                f"|tax={tax}|cost={'preset' if cost else 'default'}|dca={dca}"
            )
            run_and_check("LOTE2", label, base_payload(**overrides))


# =========================================================================== #
# LOTE 3 — Frontera + EL FIX del clasificador                                 #
# =========================================================================== #


def lote_3_clf_threshold_sweep() -> List[Dict[str, Any]]:
    print("\n=== LOTE 3a — EL FIX: barrido de umbral en clasificadores desplegados ===")
    rows: List[Dict[str, Any]] = []
    for model_name in ("xgboost_clf", "stacking_clf"):
        sweep_results = []
        for buy_threshold in (0.3, 0.5, 0.7):
            payload = base_payload(
                strategy_name="model_signal",
                model_name=model_name,
                granularity="daily",
                horizon=1,
                buy_threshold=buy_threshold,
            )
            res = run_and_check(
                "LOTE3", f"clf_sweep/{model_name}/buy_threshold={buy_threshold}", payload
            )
            n_trades = None
            total_return = None
            if res.ok and res.response:
                n_trades = res.response["n_trades"]
                total_return = res.response["metrics"]["total_return"]
            sweep_results.append({
                "model_name": model_name,
                "buy_threshold": buy_threshold,
                "ok": res.ok,
                "n_trades": n_trades,
                "total_return": total_return,
            })
            rows.append(sweep_results[-1])

        n_trades_set = {r["n_trades"] for r in sweep_results if r["n_trades"] is not None}
        ret_set = {round(r["total_return"], 8) for r in sweep_results if r["total_return"] is not None}
        varies = len(n_trades_set) > 1 or len(ret_set) > 1
        print(f"  {model_name}: {sweep_results}")
        print(
            f"  -> {'EL FIX FUNCIONA: la señal varía con el umbral' if varies else '¡FALLO! la señal NO varía con el umbral (fix no efectivo)'}"
        )
        record(CheckResult(
            "LOTE3", f"clf_threshold_varies/{model_name}", {}, varies,
            error="" if varies else "n_trades/total_return idénticos en los 3 umbrales — el fix no tuvo efecto",
        ))
    return rows


def lote_3_frontera() -> None:
    print("\n=== LOTE 3b — Casos frontera ===")

    # Fecha pre-2000: NO debe petar; debe recortar en silencio (sin aviso,
    # comportamiento documentado en el recon, no se arregla aquí).
    payload = base_payload(strategy_name="buy_and_hold", start_date="1990-01-01", end_date="2005-01-01")
    res = run_and_check("LOTE3", "fecha_pre_2000 (sin peta, recorte silencioso)", payload)
    if res.ok and res.response:
        actual_start = res.response["start_date"]
        truncated_ok = actual_start >= "2000-01-03"
        has_warning_field = "data_truncated" in res.response or "warning" in res.response
        print(
            f"  start_date solicitado=1990-01-01, start_date real={actual_start} "
            f"(recortado: {truncated_ok}); campo de aviso presente: {has_warning_field} "
            f"(esperado: False — no se arregla en esta ronda, solo se documenta)"
        )
        record(CheckResult(
            "LOTE3", "fecha_pre_2000_recorta_a_datos_reales", payload, truncated_ok,
            error="" if truncated_ok else f"start_date real {actual_start} es anterior a los datos disponibles",
        ))

    # Ventana de 1 día
    run_and_check(
        "LOTE3", "ventana_1_dia",
        base_payload(strategy_name="buy_and_hold", start_date="2010-01-04", end_date="2010-01-05"),
    )

    # Capital extremo
    run_and_check("LOTE3", "capital_1_eur", base_payload(strategy_name="buy_and_hold", initial_capital=1.0))
    run_and_check("LOTE3", "capital_10M_eur", base_payload(strategy_name="buy_and_hold", initial_capital=10_000_000.0))

    # mean_reversion con los 3 filtros activos (incluye use_model_filter sin
    # que el router cargue predicciones para mean_reversion — se espera que
    # el filtro modelo actúe como "siempre False" y no dé señal de compra;
    # documentado, no se arregla aquí).
    run_and_check(
        "LOTE3", "mean_reversion_3_filtros",
        base_payload(
            strategy_name="mean_reversion",
            use_momentum_filter=True, momentum_lookback=20,
            use_ma_filter=True, ma_window=50,
            use_model_filter=True, model_buy_threshold=0.0,
        ),
    )

    # Corto habilitado en clasificador
    run_and_check(
        "LOTE3", "allow_short_clasificador",
        base_payload(
            strategy_name="model_signal", model_name="xgboost_clf",
            allow_short=True, buy_threshold=0.6, sell_threshold=0.4,
        ),
    )


# =========================================================================== #
# ORÁCULO B&H — corrección dura                                               #
# =========================================================================== #


def oracle_buy_and_hold() -> None:
    print("\n=== ORÁCULO B&H — cálculo independiente vs respuesta del endpoint ===")

    from data_pipeline.backtest.tax import TaxCalculator, TaxRegime
    from data_pipeline.backtest.transaction_costs import TransactionCostModel

    windows = [
        ("2005-01-03", "2020-01-02", 10_000.0, "irpf_individual"),
        ("2015-01-02", "2019-12-31", 25_000.0, "irpf_individual"),
        ("2010-01-04", "2012-12-31", 5_000.0, "is_pyme"),
    ]

    for start, end, capital, tax_regime_str in windows:
        label = f"B&H {start}->{end} cap={capital} tax={tax_regime_str}"
        prices = get_price_series(TICKER, start, end)
        if len(prices) < 2:
            record(CheckResult("ORACLE", label, {}, False, error="sin precios suficientes en BD"))
            continue

        p0 = float(prices.iloc[0])
        p1 = float(prices.iloc[-1])

        # Mismo cost_model que reconstruye el router cuando no se pasan
        # commission_bps/slippage_bps/broker_preset (legacy transaction_cost
        # default = 0.001): api/routers/backtest.py, rama "else" del punto 6b.
        transaction_cost = 0.001
        total_bps = transaction_cost * 10_000
        slippage_bps = max(0.5, total_bps * 0.286)
        commission_bps = max(0.0, total_bps - slippage_bps)
        cost_model = TransactionCostModel(commission_bps=commission_bps, slippage_bps=slippage_bps)

        buy_cost = cost_model.apply(capital)["total"]
        shares = (capital - buy_cost) / p0

        close_value = shares * p1
        sell_cost = cost_model.apply(close_value)["total"]
        equity_final = close_value - sell_cost

        profit = equity_final - capital
        # metrics.py:343-357 (compute_all_metrics): la corrección "total_contributed"
        # se aplica SIEMPRE (total_contributed = initial_capital por defecto, incluso
        # sin DCA — ver BacktestEngine.reset()), no solo cuando hay aportaciones
        # reales. Por tanto total_return = profit / initial_capital, NUNCA
        # profit / curve.iloc[0] (que sería el equity tras descontar el coste de
        # la compra inicial). Confirmado empíricamente con este oráculo.
        total_return_oracle = profit / capital

        regime_map = {
            "irpf_individual": TaxRegime.IRPF_INDIVIDUAL,
            "is_pyme": TaxRegime.IS_PYME,
            "is_general": TaxRegime.IS_GENERAL,
        }
        calc = TaxCalculator(regime_map[tax_regime_str])
        gains = [profit] if profit > 0 else []
        losses = [profit] if profit < 0 else []
        tax_result = calc.compute_tax_due(gains, losses)
        net_after_tax_oracle = tax_result["net_after_tax"]

        # Hallazgo esperado (no se corrige en esta ronda, fuera de alcance):
        # backtest_engine.py finalize(), rama force_liquidation=True, calcula
        # la base imponible con sell_price_per_share=last_price SIN descontar
        # el coste de venta (a diferencia del cierre de posición dentro de
        # step(), que sí usa price*(1-transaction_cost_rate)). El cash sí
        # descuenta el coste de venta. Efecto: la ganancia fiscal reportada
        # está sobrestimada en, aproximadamente, el coste de venta (sell_cost,
        # impreso más abajo), lo que en el tramo IRPF/IS aplicable se traduce
        # en un impuesto ligeramente mayor al que correspondería si el coste
        # de venta también se descontara de la base imponible. Este oráculo
        # usa la base "económicamente correcta" (coste simétrico en compra y
        # venta) a propósito, para exponer la discrepancia.

        payload = base_payload(
            strategy_name="buy_and_hold", start_date=start, end_date=end,
            initial_capital=capital, tax_regime=tax_regime_str,
        )
        try:
            r = call_backtest(payload)
            r.raise_for_status()
            body = r.json()
        except Exception as exc:
            record(CheckResult("ORACLE", label, payload, False, error=str(exc)))
            continue

        endpoint_total_return = body["metrics"]["total_return"]
        endpoint_final_capital = body["metrics"]["final_capital"]
        endpoint_net_after_tax = body["net_gain_after_tax"]

        tol_return = 1e-4       # fracción; ~1bp de tolerancia (redondeos a 4 decimales en %)
        tol_capital = 0.05      # €
        tol_tax = 0.05          # € — post-fix: gate estricto sobre la base fiscal SIN sesgo

        err_return  = abs(endpoint_total_return - total_return_oracle)
        err_capital = abs(endpoint_final_capital - equity_final)
        err_tax     = abs(endpoint_net_after_tax - net_after_tax_oracle)  # (a) oráculo SIN sesgo — debe coincidir ahora

        # Prueba inversa (b): replicar el sesgo VIEJO (base imponible sin
        # descontar el coste de venta, last_price crudo). Antes del fix
        # coincidía al céntimo con el endpoint; después del fix DEBE dejar
        # de coincidir — si siguiera coincidiendo, el fix no tuvo efecto real.
        gains_biased  = [profit + sell_cost] if (profit + sell_cost) > 0 else []
        losses_biased = [profit + sell_cost] if (profit + sell_cost) < 0 else []
        net_after_tax_biased = calc.compute_tax_due(gains_biased, losses_biased)["net_after_tax"]
        err_tax_biased = abs(endpoint_net_after_tax - net_after_tax_biased)

        print(f"  {label}  (sell_cost={sell_cost:.4f}€)")
        print(f"    total_return:        oráculo={total_return_oracle:.8f}  endpoint={endpoint_total_return:.8f}  err={err_return:.2e}")
        print(f"    final_capital:       oráculo={equity_final:.4f}  endpoint={endpoint_final_capital:.4f}  err={err_capital:.4f}")
        print(f"    net_gain_after_tax:  (a) oráculo SIN sesgo   ={net_after_tax_oracle:.4f}  endpoint={endpoint_net_after_tax:.4f}  err={err_tax:.4f}  (gate, tol {tol_tax})")
        print(f"    net_gain_after_tax:  (b) oráculo CON sesgo viejo={net_after_tax_biased:.4f}  endpoint={endpoint_net_after_tax:.4f}  err={err_tax_biased:.4f}  <- debe SER GRANDE ahora (prueba inversa)")

        # (a) + (c): retorno, capital final y AHORA TAMBIÉN la base fiscal sin
        # sesgo deben coincidir con el endpoint dentro de tolerancia estricta.
        ok_core = err_return <= tol_return and err_capital <= tol_capital
        ok_tax_fixed = err_tax <= tol_tax
        record(CheckResult(
            "ORACLE", f"{label} [return+capital, no-regresión del cash]", payload, ok_core,
            error="" if ok_core else f"return_err={err_return:.2e}(tol {tol_return}) capital_err={err_capital:.4f}(tol {tol_capital})",
        ))
        record(CheckResult(
            "ORACLE_TAX_FIX", f"{label} [base fiscal SIN sesgo == endpoint, el gate]", payload, ok_tax_fixed,
            error="" if ok_tax_fixed else f"tax_err={err_tax:.4f}(tol {tol_tax}) — el fix no cuadra",
        ))
        # (b) prueba inversa: el sesgo viejo debe DEJAR de coincidir (si
        # err_tax_biased fuera pequeño, significaría que el fix no cambió nada).
        sesgo_ya_no_aplica = err_tax_biased > tol_tax
        record(CheckResult(
            "ORACLE_TAX_INVERSE", f"{label} [sesgo viejo YA NO coincide]", payload, sesgo_ya_no_aplica,
            error="" if sesgo_ya_no_aplica else f"el sesgo viejo TODAVÍA coincide (err={err_tax_biased:.4f}) — el fix no tuvo efecto",
        ))


# =========================================================================== #
# Reporte final                                                                #
# =========================================================================== #


def print_summary() -> int:
    print("\n" + "=" * 78)
    print("RESUMEN")
    print("=" * 78)

    by_lote: Dict[str, List[CheckResult]] = {}
    for r in RESULTS:
        by_lote.setdefault(r.lote, []).append(r)

    total_ok = total_fail = 0
    for lote, items in by_lote.items():
        ok = sum(1 for r in items if r.ok)
        fail = len(items) - ok
        total_ok += ok
        total_fail += fail
        print(f"  {lote:8s}: {ok:4d} OK / {fail:4d} FALLO  (total {len(items)})")

    print(f"  {'TOTAL':8s}: {total_ok:4d} OK / {total_fail:4d} FALLO  (total {len(RESULTS)})")

    if total_fail:
        print("\nFALLOS:")
        for r in RESULTS:
            if not r.ok:
                print(f"  - [{r.lote}] {r.label}: {r.error}")

    return 1 if total_fail else 0


def main() -> int:
    try:
        requests.get(f"{BASE_URL}/docs", timeout=5).raise_for_status()
    except Exception as exc:
        print(f"ERROR: el endpoint no responde en {BASE_URL} ({exc}). Arranca uvicorn primero.", file=sys.stderr)
        return 2

    lote_1()
    lote_2()
    lote_3_clf_threshold_sweep()
    lote_3_frontera()
    oracle_buy_and_hold()

    return print_summary()


if __name__ == "__main__":
    sys.exit(main())
