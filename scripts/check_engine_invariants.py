"""
scripts/check_invariants.py
============================
Evidencia reejecutable (sin BD, sin servidor) de los 2 fixes de la tanda 3
backend sobre BacktestEngine:

  B9  — Posición fantasma: al abrir una posición, si las acciones
        resultantes son ~0 (sizing_fraction=0.0 o cash~0€), la posición NO
        se marca como abierta -- queda FLAT para que el siguiente step()
        reintente. Aplica a LONG y SHORT.
  B10 — Aportaciones con ModelSignal: si al llegar una aportación la
        posición ya está en LARGO, se reinvierte aplicando el
        sizing_fraction vigente (abre lote nuevo, con purchase_log para
        wash-sale). Con SHORT o FLAT se queda en cash, como antes.

No modifica nada (no toca BD ni ficheros del proyecto) -- solo instancia
BacktestEngine/run_backtest sobre series sintéticas deterministas (seed
fija) e imprime números reales.

USO:
    python scripts/check_invariants.py
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np
import pandas as pd

from data_pipeline.backtest.backtest_engine import (
    ContributionTranche,
    PeriodicContributionSchedule,
    run_backtest,
)
from data_pipeline.backtest.sizing import SizingMethod
from data_pipeline.backtest.strategies import ModelSignalStrategy, Signal

RESULTS: list[tuple[str, bool, str]] = []


def check(name: str, ok: bool, detail: str) -> None:
    RESULTS.append((name, ok, detail))
    tag = "OK  " if ok else "FAIL"
    print(f"[{tag}] {name}")
    print(f"      {detail}")


def _trend_prices(n: int, start: str, daily_rate: float, seed: int, noise_std: float = 0.0005) -> pd.Series:
    dates = pd.bdate_range(start, periods=n)
    rng = np.random.default_rng(seed)
    noise = rng.normal(0.0, noise_std, n)
    trend = 100.0 * ((1.0 + daily_rate) ** np.arange(n))
    return pd.Series(trend * (1 + noise), index=dates, name="TEST")


# =========================================================================== #
# Invariante 1 (B9) — SHORT no se abre fantasma                               #
# =========================================================================== #

def invariant_1_no_ghost_short() -> None:
    n = 120
    prices = _trend_prices(n, "2022-01-03", daily_rate=-0.002, seed=7)
    predicted_returns = pd.Series(np.full(n, -0.01), index=prices.index)

    strategy = ModelSignalStrategy(
        task_type="regression", buy_threshold=0.001, sell_threshold=-0.001,
        allow_short=True,
    )
    result = run_backtest(
        prices, strategy,
        initial_capital=10_000.0,
        sizing_method=SizingMethod.KELLY,
        kelly_half=False,
        allow_short=True,
        predicted_returns=predicted_returns,
    )

    short_steps = [s for s in result.steps if s.position == Signal.SHORT]
    n_short_zero_shares = sum(1 for s in short_steps if s.shares == 0.0)
    # Excluye el último step: finalize(force_liquidation=True) SIEMPRE lo
    # reescribe a position=0/trade_executed=True al cerrar la posición real
    # abierta al final -- no es una posición fantasma, es el cierre forzado
    # intencional del backtest (y conserva el `signal` original sin FLATear).
    # signal en un step fantasma se reporta como FLAT (ver step()), así que
    # el detector no compara contra el signal original -- en este escenario
    # (predicción negativa constante) la estrategia nunca emite FLAT por sí
    # misma, así que cualquier FLAT con trade_executed=True (fuera del
    # cierre forzado final) solo puede venir de una posición fantasma.
    flat_before = [s for s in result.steps[:-1] if s.position == Signal.FLAT]
    n_flat_trade_executed = sum(1 for s in flat_before if s.trade_executed)

    ok = (
        len(short_steps) > 0
        and n_short_zero_shares == 0
        and n_flat_trade_executed == 0
        and result.n_short_trades == 1
    )
    check(
        "1 (B9) SHORT sin posición fantasma",
        ok,
        f"n_steps_SHORT={len(short_steps)}  con_shares==0={n_short_zero_shares}  "
        f"n_short_trades={result.n_short_trades}  "
        f"n_short_fantasma_contado_como_trade={n_flat_trade_executed}",
    )


# =========================================================================== #
# Invariante 2 (B9) — LONG no se abre fantasma                                #
# =========================================================================== #

def invariant_2_no_ghost_long() -> None:
    n = 120
    prices = _trend_prices(n, "2022-01-03", daily_rate=0.002, seed=11)
    predicted_returns = pd.Series(np.full(n, 0.01), index=prices.index)

    strategy = ModelSignalStrategy(
        task_type="regression", buy_threshold=0.001, sell_threshold=-0.001,
    )
    result = run_backtest(
        prices, strategy,
        initial_capital=10_000.0,
        sizing_method=SizingMethod.KELLY,
        kelly_half=False,
        predicted_returns=predicted_returns,
    )

    long_steps = [s for s in result.steps if s.position == Signal.LONG]
    n_long_zero_shares = sum(1 for s in long_steps if s.shares == 0.0)
    # Ver comentario equivalente en invariant_1 sobre por qué se excluye el
    # último step y no se compara contra el signal original.
    flat_before = [s for s in result.steps[:-1] if s.position == Signal.FLAT]
    n_flat_trade_executed = sum(1 for s in flat_before if s.trade_executed)

    ok = (
        len(long_steps) > 0
        and n_long_zero_shares == 0
        and n_flat_trade_executed == 0
        and result.n_long_trades == 1
    )
    check(
        "2 (B9) LONG sin posición fantasma",
        ok,
        f"n_steps_LONG={len(long_steps)}  con_shares==0={n_long_zero_shares}  "
        f"n_long_trades={result.n_long_trades}  "
        f"n_long_fantasma_contado_como_trade={n_flat_trade_executed}",
    )


# =========================================================================== #
# Invariante 3 (B10) — aportaciones con LONG se reinvierten                   #
# =========================================================================== #

def invariant_3_contributions_reinvest_when_long() -> None:
    n = 400
    prices = _trend_prices(n, "2020-01-02", daily_rate=0.0006, seed=5, noise_std=0.0008)
    predicted_returns = pd.Series(np.full(n, 0.01), index=prices.index)

    strategy = ModelSignalStrategy(task_type="regression", buy_threshold=0.001, sell_threshold=-0.001)
    sched = PeriodicContributionSchedule(tranches=[
        ContributionTranche(amount=300.0, frequency="monthly"),
    ])

    result = run_backtest(
        prices, strategy,
        initial_capital=10_000.0,
        sizing_method=SizingMethod.FULL,
        predicted_returns=predicted_returns,
        contribution_schedule=sched,
    )

    long_steps = [s for s in result.steps if s.position == Signal.LONG]
    flagged = [s for s in long_steps if s.equity > 0 and s.cash > 0.01 * s.equity]
    avg_cash_pct = (
        float(np.mean([s.cash / s.equity for s in flagged])) * 100.0 if flagged else 0.0
    )
    buy_events = [
        e for e in result.contribution_events
        if e.get("type") == "contribution" and e.get("shares", 0) > 0
    ]

    ok = len(flagged) == 0 and len(buy_events) >= result.n_contributions - 1
    check(
        "3 (B10) Aportaciones se reinvierten con LONG abierto",
        ok,
        f"n_contributions={result.n_contributions}  n_steps_LONG={len(long_steps)}  "
        f"dias_LONG_con_cash>1%equity={len(flagged)}/{len(long_steps)} "
        f"(cash medio en esos días: {avg_cash_pct:.2f}% de equity)  "
        f"aportaciones_que_compraron={len(buy_events)}/{result.n_contributions}",
    )


# =========================================================================== #
# Invariante 4 (B10, regresión) — aportaciones con SHORT/FLAT siguen en cash  #
# =========================================================================== #

def invariant_4_contributions_stay_cash_when_short() -> None:
    n = 260
    prices = _trend_prices(n, "2020-01-02", daily_rate=-0.0006, seed=13, noise_std=0.0008)
    predicted_returns = pd.Series(np.full(n, -0.01), index=prices.index)

    strategy = ModelSignalStrategy(
        task_type="regression", buy_threshold=0.001, sell_threshold=-0.001,
        allow_short=True,
    )
    sched = PeriodicContributionSchedule(tranches=[
        ContributionTranche(amount=300.0, frequency="monthly"),
    ])

    result = run_backtest(
        prices, strategy,
        initial_capital=10_000.0,
        sizing_method=SizingMethod.FULL,
        allow_short=True,
        predicted_returns=predicted_returns,
        contribution_schedule=sched,
    )

    short_steps = [s for s in result.steps if s.position == Signal.SHORT]
    buy_events_during_short = [
        e for e in result.contribution_events
        if e.get("type") == "contribution" and e.get("shares", 0) > 0
    ]

    ok = len(short_steps) > 0 and result.n_contributions > 0 and len(buy_events_during_short) == 0
    check(
        "4 (B10, regresión) Aportaciones NO compran con SHORT abierto",
        ok,
        f"n_contributions={result.n_contributions}  n_steps_SHORT={len(short_steps)}  "
        f"aportaciones_que_compraron_estando_en_SHORT={len(buy_events_during_short)} "
        f"(esperado 0 -- deben quedarse en cash)",
    )


def main() -> int:
    print("=== check_invariants.py — evidencia B9 (posición fantasma) + B10 (reinversión de aportaciones) ===\n")
    invariant_1_no_ghost_short()
    invariant_2_no_ghost_long()
    invariant_3_contributions_reinvest_when_long()
    invariant_4_contributions_stay_cash_when_short()

    n_ok = sum(1 for _, ok, _ in RESULTS if ok)
    print(f"\n=== RESUMEN: {n_ok}/{len(RESULTS)} invariantes OK ===")
    if n_ok < len(RESULTS):
        for name, ok, detail in RESULTS:
            if not ok:
                print(f"  FAIL: {name} -- {detail}")
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
