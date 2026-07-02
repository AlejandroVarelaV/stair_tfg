"""
data_pipeline/backtest/regime_metrics.py
==========================================
Calcula métricas económicas por régimen de mercado a partir de un BacktestResult.

Uso correcto:
  from data_pipeline.backtest.backtest_engine import run_backtest
  from data_pipeline.backtest.transaction_costs import DEFAULT_COST_MODEL
  from data_pipeline.backtest.regime_metrics import compute_regime_metrics

  result = run_backtest(prices, strategy, cost_model=DEFAULT_COST_MODEL)
  rows = compute_regime_metrics(result)

Diseño
------
- Extrae retornos diarios limpios (post-costes) de BacktestResult.steps.
- Segmenta por MARKET_REGIMES sin cruzar fronteras de régimen: el MDD se
  calcula desde cero dentro de cada régimen (no arrastra drawdowns anteriores).
- Guarda mínimo de MIN_OBS=30 observaciones para evitar métricas espurias.
- down_capture requiere benchmark_equity en el BacktestResult; si no existe
  o hay menos de MIN_OBS solapamientos se deja como None.

El cálculo de Sharpe/Sortino usa granularity='daily' (252 períodos/año)
porque los retornos en steps son siempre diarios independientemente de la
granularidad con que se entrenó el modelo.
"""

from __future__ import annotations

from typing import Dict, List, Optional

import numpy as np
import pandas as pd

from data_pipeline.backtest.metrics import (
    calmar_ratio,
    down_capture,
    max_drawdown,
    sharpe_ratio,
    sortino_ratio,
)

# ── Constantes ───────────────────────────────────────────────────────────────

MIN_OBS: int = 30

MARKET_REGIMES: List[tuple] = [
    ("dotcom_bust",      "2000-03-10", "2002-10-09"),
    ("post_dotcom_bull", "2002-10-10", "2007-10-09"),
    ("gfc",              "2007-10-10", "2009-03-09"),
    ("long_bull",        "2009-03-10", "2020-02-19"),
    ("covid_crash",      "2020-02-20", "2020-03-23"),
    ("post_covid_bull",  "2020-03-24", "2022-01-03"),
    ("fed_bear",         "2022-01-04", "2022-12-31"),
    ("recovery_2023",    "2023-01-01", "2023-12-31"),
    ("current",          "2024-01-01", "2026-12-31"),
]


# ── Función pública ───────────────────────────────────────────────────────────

def compute_regime_metrics(result) -> List[Dict]:
    """
    Segmenta los retornos diarios limpios de result por régimen de mercado.

    Parameters
    ----------
    result : BacktestResult
        Resultado de run_backtest(). Se leen result.steps (para retornos
        diarios reales, post-costes) y result.benchmark_equity (para
        down_capture, opcional).

    Returns
    -------
    list of dict
        Una entrada por régimen con al menos 1 observación. Campos:

        regime            str   — nombre del régimen
        period_start      str   — fecha de inicio del régimen (YYYY-MM-DD)
        period_end        str   — fecha de fin del régimen (YYYY-MM-DD)
        n_obs             int   — observaciones (días) en el régimen
        sharpe            float | None  — Sharpe anualizado (daily); None si n < MIN_OBS
        sortino           float | None  — Sortino anualizado; None si n < MIN_OBS
        max_drawdown_pct  float | None  — MDD en % (0-100), dentro del régimen; None si n < MIN_OBS
        calmar            float | None  — Calmar ratio; None si n < MIN_OBS o MDD=0
        down_capture      float | None  — Down-capture vs benchmark; None si sin benchmark
                                          o n_solapamiento < MIN_OBS
    """
    if not result.steps:
        return []

    dates = pd.DatetimeIndex(pd.to_datetime([s.date for s in result.steps]))
    rets  = pd.Series([s.daily_return for s in result.steps], index=dates, dtype=float)

    bm_rets: Optional[pd.Series] = None
    if result.benchmark_equity is not None and len(result.benchmark_equity) > 1:
        bm_eq = result.benchmark_equity
        if not isinstance(bm_eq.index, pd.DatetimeIndex):
            bm_eq = bm_eq.copy()
            bm_eq.index = pd.to_datetime(bm_eq.index)
        bm_rets = bm_eq.pct_change().dropna()

    rows: List[Dict] = []
    for regime_name, start_str, end_str in MARKET_REGIMES:
        start_ts = pd.Timestamp(start_str)
        end_ts   = pd.Timestamp(end_str)
        mask = (dates >= start_ts) & (dates <= end_ts)
        seg  = rets[mask]
        n    = len(seg)

        if n == 0:
            continue

        row: Dict = {
            "regime":           regime_name,
            "period_start":     start_str,
            "period_end":       end_str,
            "n_obs":            n,
            "sharpe":           None,
            "sortino":          None,
            "max_drawdown_pct": None,
            "calmar":           None,
            "down_capture":     None,
        }

        if n >= MIN_OBS:
            # Equity curve starting at 1.0 — no cross-regime drawdown
            equity_arr = np.concatenate([[1.0], np.cumprod(1.0 + seg.values)])
            equity     = pd.Series(equity_arr.astype(float))

            sr = sharpe_ratio(seg, granularity="daily")
            row["sharpe"] = _finite(sr)

            so = sortino_ratio(seg, granularity="daily")
            row["sortino"] = _finite(so)

            mdd = max_drawdown(equity)
            if np.isfinite(mdd):
                row["max_drawdown_pct"] = round(float(mdd) * 100.0, 4)

            cal = calmar_ratio(equity, granularity="daily")
            row["calmar"] = _finite(cal)

            if bm_rets is not None:
                common = seg.index.intersection(bm_rets.index)
                if len(common) >= MIN_OBS:
                    dc = down_capture(seg[common], bm_rets[common])
                    row["down_capture"] = _finite(dc)

        rows.append(row)

    return rows


def _finite(val: float) -> Optional[float]:
    """Devuelve el valor redondeado si es finito, None en caso contrario."""
    if val is None or not np.isfinite(val):
        return None
    return round(float(val), 6)
