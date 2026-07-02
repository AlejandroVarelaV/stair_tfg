"""
data_pipeline/backtest/metrics.py

Métricas de rendimiento del backtest:
  - Sharpe Ratio
  - Maximum Drawdown
  - Calmar Ratio
  - Comparación vs benchmark buy-and-hold

Referencias:
  Sharpe, W. F. (1994). The Sharpe ratio. The Journal of Portfolio
  Management, 21(1), 49–58. https://doi.org/10.3905/jpm.1994.409501

  Young, T. W. (1991). Calmar ratio: A smoother tool. Futures, 20(1), 40.
"""

from __future__ import annotations

import logging
from bisect import bisect_left, bisect_right
from datetime import date as _date
from typing import Dict, List, Optional

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)

RISK_FREE_RATE_ANNUAL = 0.0    # rf=0: convención uniforme con evaluación OOS (metrics_sharpe.py)

# Periodos por año según granularidad — necesario para anualizar correctamente.
# Usar sqrt(252) con datos semanales sobreestima el Sharpe ~2.2×.
# Ref: Lo, A. W. (2002). The statistics of Sharpe ratios.
#      Financial Analysts Journal, 58(4), 36–52.
PERIODS_PER_YEAR: Dict[str, int] = {
    "daily":   252,
    "weekly":   52,
    "monthly":  12,
}

# Alias de compatibilidad (valor diario, el más común)
TRADING_DAYS_PER_YEAR = PERIODS_PER_YEAR["daily"]


def _resolve_periods(granularity: str, periods_per_year: Optional[int]) -> int:
    """Devuelve periods_per_year explícito o lo infiere de granularity."""
    if periods_per_year is not None:
        return periods_per_year
    return PERIODS_PER_YEAR.get(granularity, TRADING_DAYS_PER_YEAR)


def sharpe_ratio(
    returns: pd.Series,
    risk_free_annual: float = RISK_FREE_RATE_ANNUAL,
    periods_per_year: Optional[int] = None,
    granularity: str = "daily",
) -> float:
    """
    Sharpe Ratio anualizado.

    SR = (μ_excess / σ) * sqrt(periods_per_year)

    donde μ_excess = retorno medio periódico − tasa libre de riesgo periódica.

    IMPORTANTE: usar la granularidad correcta evita sesgos significativos.
    Con datos semanales, sqrt(52) en lugar de sqrt(252) reduce el Sharpe
    en un factor ≈ 2.20. Ignorarlo infla el Sharpe artificialmente.
    Ref: Lo, A. W. (2002). The statistics of Sharpe ratios.
         Financial Analysts Journal, 58(4), 36–52.

    Args:
        returns:          Series de retornos periódicos.
        risk_free_annual: Tasa libre de riesgo anual (decimal). Default 0.0 (uniforme con OOS).
        periods_per_year: Número de períodos en un año. Si None, se infiere
                          de `granularity`.
        granularity:      'daily' | 'weekly' | 'monthly'. Usado solo si
                          periods_per_year es None.

    Returns:
        Sharpe Ratio anualizado. NaN si no hay datos o varianza = 0.
    """
    n_periods = _resolve_periods(granularity, periods_per_year)
    returns = pd.Series(returns).dropna()
    if len(returns) < 2:
        return float("nan")

    rf_per_period = (1 + risk_free_annual) ** (1 / n_periods) - 1
    excess = returns - rf_per_period
    std    = excess.std(ddof=1)
    if std == 0:
        return float("nan")

    sr = (excess.mean() / std) * np.sqrt(n_periods)
    return float(sr)


def max_drawdown(equity_curve: pd.Series) -> float:
    """
    Máxima caída desde el máximo histórico (Maximum Drawdown).

    MDD = max_t { (peak_t - trough_t) / peak_t }

    Args:
        equity_curve: Series de valores de cartera (precios, no retornos).

    Returns:
        MDD como fracción positiva [0, 1]. 0 = nunca cayó.
    """
    curve = pd.Series(equity_curve).dropna()
    if len(curve) < 2:
        return 0.0
    rolling_peak = curve.cummax()
    drawdowns    = (rolling_peak - curve) / rolling_peak
    return float(drawdowns.max())


def calmar_ratio(
    equity_curve: pd.Series,
    periods_per_year: Optional[int] = None,
    granularity: str = "daily",
) -> float:
    """
    Calmar Ratio: CAGR / |Max Drawdown|.

    Convención: el CAGR se calcula sobre el período completo del
    equity_curve, no solo el último año.

    Un Calmar > 1 indica que el retorno anualizado compensa el drawdown.

    Args:
        equity_curve:    Series de valores de cartera.
        periods_per_year: Períodos por año. Si None, se infiere de granularity.
        granularity:     'daily' | 'weekly' | 'monthly'.

    Returns:
        Calmar Ratio. NaN si MDD == 0 o datos insuficientes.

    References:
        Young, T. W. (1991). Calmar ratio: A smoother tool.
        Futures, 20(1), 40.
    """
    n_periods = _resolve_periods(granularity, periods_per_year)
    curve = pd.Series(equity_curve).dropna()
    if len(curve) < 2:
        return float("nan")

    mdd = max_drawdown(curve)
    if mdd == 0:
        return float("nan")

    n = len(curve)
    total_ret = curve.iloc[-1] / curve.iloc[0]
    cagr = total_ret ** (n_periods / n) - 1
    return float(cagr / mdd)


def annualized_return(
    equity_curve: pd.Series,
    periods_per_year: Optional[int] = None,
    granularity: str = "daily",
) -> float:
    """CAGR a partir de la curva de equity."""
    n_periods = _resolve_periods(granularity, periods_per_year)
    curve = pd.Series(equity_curve).dropna()
    if len(curve) < 2:
        return float("nan")
    n = len(curve)
    total = curve.iloc[-1] / curve.iloc[0]
    return float(total ** (n_periods / n) - 1)


def total_return(equity_curve: pd.Series) -> float:
    """Retorno total simple (no anualizado)."""
    curve = pd.Series(equity_curve).dropna()
    if len(curve) < 2:
        return float("nan")
    return float(curve.iloc[-1] / curve.iloc[0] - 1)


def sortino_ratio(
    returns: pd.Series,
    mar_annual: float = 0.0,
    periods_per_year: Optional[int] = None,
    granularity: str = "daily",
) -> float:
    """
    Sortino Ratio anualizado.

    SR_sortino = (mean_return_annual - MAR_annual) / downside_std_annual

    Downside std usa TODOS los períodos (semi-varianza target):
      downside_std_periodic = sqrt(mean(min(r_t - MAR_periodic, 0)^2))

    Un Sortino alto indica que el exceso de retorno no proviene de
    pérdidas desproporcionadas — métrica clave en períodos de crisis.

    Args:
        returns:          Series de retornos periódicos.
        mar_annual:       Minimum Acceptable Return anual (decimal). Default 0.
        periods_per_year: Períodos por año. Si None, infiere de granularity.
        granularity:      'daily' | 'weekly' | 'monthly'.

    Returns:
        Sortino Ratio anualizado. NaN si datos insuficientes o sin downside.
    """
    n_periods = _resolve_periods(granularity, periods_per_year)
    returns = pd.Series(returns).dropna()
    if len(returns) < 2:
        return float("nan")

    mar_periodic = (1 + mar_annual) ** (1 / n_periods) - 1
    downside = np.minimum(returns.values - mar_periodic, 0.0)
    downside_var = np.mean(downside ** 2)
    if downside_var < 1e-20:
        return float("nan")

    downside_std_periodic = np.sqrt(downside_var)
    mean_excess_periodic = returns.mean() - mar_periodic
    sortino = (mean_excess_periodic / downside_std_periodic) * np.sqrt(n_periods)
    return float(sortino)


def up_capture(
    strategy_returns: pd.Series,
    benchmark_returns: pd.Series,
) -> float:
    """
    Up-Capture Ratio.

    Porcentaje del retorno de mercado alcista que captura la estrategia.
    up_capture = mean(strategy_ret | benchmark_ret > 0) / mean(benchmark_ret | benchmark_ret > 0)

    Un up_capture > 1 significa que la estrategia supera al benchmark en
    períodos alcistas. Deseable: up_capture alto + down_capture bajo.

    Args:
        strategy_returns:  Series de retornos periódicos de la estrategia.
        benchmark_returns: Series de retornos periódicos del benchmark.

    Returns:
        Up-capture ratio. NaN si no hay períodos alcistas o retorno medio = 0.
    """
    strategy_returns  = pd.Series(strategy_returns).dropna()
    benchmark_returns = pd.Series(benchmark_returns).dropna()
    common = strategy_returns.index.intersection(benchmark_returns.index)
    if len(common) == 0:
        return float("nan")
    strat = strategy_returns.loc[common]
    bm    = benchmark_returns.loc[common]

    up_mask = bm > 0
    if up_mask.sum() == 0:
        return float("nan")
    bm_up_mean = bm[up_mask].mean()
    if abs(bm_up_mean) < 1e-12:
        return float("nan")
    return float(strat[up_mask].mean() / bm_up_mean)


def down_capture(
    strategy_returns: pd.Series,
    benchmark_returns: pd.Series,
) -> float:
    """
    Down-Capture Ratio.

    Porcentaje de la caída de mercado que sufre la estrategia.
    down_capture = mean(strategy_ret | benchmark_ret < 0) / mean(benchmark_ret | benchmark_ret < 0)

    Un down_capture < 1 significa que la estrategia pierde menos que el
    benchmark en períodos bajistas — métrica de protección en crisis.

    Args:
        strategy_returns:  Series de retornos periódicos de la estrategia.
        benchmark_returns: Series de retornos periódicos del benchmark.

    Returns:
        Down-capture ratio. NaN si no hay períodos bajistas o retorno medio = 0.
    """
    strategy_returns  = pd.Series(strategy_returns).dropna()
    benchmark_returns = pd.Series(benchmark_returns).dropna()
    common = strategy_returns.index.intersection(benchmark_returns.index)
    if len(common) == 0:
        return float("nan")
    strat = strategy_returns.loc[common]
    bm    = benchmark_returns.loc[common]

    down_mask = bm < 0
    if down_mask.sum() == 0:
        return float("nan")
    bm_down_mean = bm[down_mask].mean()
    if abs(bm_down_mean) < 1e-12:
        return float("nan")
    return float(strat[down_mask].mean() / bm_down_mean)


def compute_all_metrics(
    equity_curve: pd.Series,
    daily_returns: pd.Series,
    benchmark_equity: Optional[pd.Series] = None,
    initial_capital: float = 10_000.0,
    risk_free_annual: float = RISK_FREE_RATE_ANNUAL,
    periods_per_year: Optional[int] = None,
    granularity: str = "daily",
    first_trade_date: Optional[pd.Timestamp] = None,
    total_contributed: Optional[float] = None,
    net_gain_after_tax_strategy: Optional[float] = None,
    net_gain_after_tax_bh: Optional[float] = None,
) -> Dict[str, float]:
    """
    Calcula todas las métricas de rendimiento de una sola vez.

    Args:
        equity_curve:      Series de valores de cartera día a día.
        daily_returns:     Series de retornos periódicos de la estrategia.
        benchmark_equity:  Curva de equity del benchmark (buy & hold SPY),
                           alineada con el mismo índice que equity_curve.
                           Se recorta a partir de first_trade_date si se
                           proporciona, para una comparación justa.
        initial_capital:   Capital inicial en euros.
        risk_free_annual:  Tasa libre de riesgo anual.
        periods_per_year:  Períodos por año. Si None, se infiere de granularity.
        granularity:       'daily' | 'weekly' | 'monthly'. Afecta a Sharpe
                           y Calmar. Un granularity incorrecto infla el Sharpe
                           artificialmente (sqrt(252) vs sqrt(52)).
        first_trade_date:  Fecha de la primera operación de la estrategia.
                           Si se proporciona, el benchmark se recorta a partir
                           de esa fecha para evitar una ventaja temporal injusta
                           (el benchmark no puede llevar 30 días de ventaja si
                           la estrategia no operó durante ese período).

    Returns:
        Diccionario con todas las métricas.
    """
    n_periods = _resolve_periods(granularity, periods_per_year)

    mdd  = max_drawdown(equity_curve)
    sr   = sharpe_ratio(daily_returns, risk_free_annual, n_periods)
    cr   = calmar_ratio(equity_curve, n_periods)
    ann  = annualized_return(equity_curve, n_periods)
    tot  = total_return(equity_curve)

    # When DCA contributions exist, equity growth includes deposited cash —
    # not just investment gains. Correct to profit / total_contributed so
    # that a strategy with 0 trades shows total_return ≈ 0 rather than
    # reflecting the capital accumulation as if it were investment return.
    if total_contributed is not None and total_contributed > 0:
        final_eq = float(equity_curve.iloc[-1]) if len(equity_curve) > 0 else initial_capital
        profit   = final_eq - total_contributed
        tot      = profit / total_contributed
        curve    = pd.Series(equity_curve).dropna()
        n        = len(curve)
        if n >= 2 and n_periods > 0:
            ann = (1.0 + tot) ** (n_periods / n) - 1.0
        else:
            ann = float("nan")

    srt  = sortino_ratio(daily_returns, periods_per_year=n_periods)

    metrics: Dict[str, float] = {
        "total_return_pct":       round(tot * 100, 4),
        "annualized_return_pct":  round(ann * 100, 4),
        "sharpe_ratio":           round(sr,         4),
        "sortino_ratio":          round(srt,         4) if not (srt != srt) else float("nan"),
        "max_drawdown_pct":       round(mdd * 100,  4),
        "calmar_ratio":           round(cr,          4),
        "final_equity_eur":       round(equity_curve.iloc[-1], 2) if len(equity_curve) > 0 else initial_capital,
        "profit_eur":             round(equity_curve.iloc[-1] - initial_capital, 2) if len(equity_curve) > 0 else 0.0,
    }

    if benchmark_equity is not None:
        # ── Corrección 6: recortar benchmark a first_trade_date ──────────
        # Si la estrategia tarda N días en entrar, el benchmark no debe
        # acumular esos N días de retorno antes de que la estrategia opere.
        bm = benchmark_equity
        if first_trade_date is not None:
            bm_idx = pd.DatetimeIndex([pd.Timestamp(d) for d in bm.index])
            filt = bm_idx >= pd.Timestamp(first_trade_date)
            if filt.any():
                bm = bm.loc[bm.index[filt]]

        bm_tot = total_return(bm)
        bm_ann = annualized_return(bm, n_periods)
        bm_mdd = max_drawdown(bm)

        # Reconstruir retornos del benchmark para up/down capture
        bm_returns_series = bm.pct_change().dropna()
        uc = up_capture(daily_returns, bm_returns_series)
        dc = down_capture(daily_returns, bm_returns_series)

        metrics.update({
            "benchmark_total_return_pct":      round(bm_tot * 100, 4),
            "benchmark_annualized_return_pct": round(bm_ann * 100, 4),
            "benchmark_max_drawdown_pct":      round(bm_mdd * 100, 4),
            "excess_return_pct":               round((tot - bm_tot) * 100, 4),
            "beats_benchmark":                 float(tot > bm_tot),
            "up_capture":                      round(uc, 4) if not (uc != uc) else float("nan"),
            "down_capture":                    round(dc, 4) if not (dc != dc) else float("nan"),
        })

    # Return neto vs buy&hold tras IRPF — solo cuando se proporcionan los
    # ganancias netas de ambos lados (requiere cálculo fiscal previo del caller).
    if net_gain_after_tax_strategy is not None and net_gain_after_tax_bh is not None:
        excess_net = (net_gain_after_tax_strategy - net_gain_after_tax_bh) / initial_capital
        metrics["excess_return_net_pct"] = round(excess_net * 100, 4)

    return metrics


# =========================================================================== #
# Métricas ajustadas por flujos de capital                                      #
# =========================================================================== #


def calculate_twr(
    equity_curve: List[Dict],
    contribution_events: List[Dict],
) -> float:
    """
    Time-Weighted Return (encadenamiento de sub-períodos entre flujos).

    Rompe el período total en sub-períodos cada vez que se produce un flujo
    externo (aportación o retirada).  Para cada sub-período [t_i, t_{i+1}) se
    calcula:

        HPR_i = V(t_{i+1} - 1 día) / (V(t_i) + flujo_en_t_i)

    donde V es el portfolio_value en esa fecha y flujo_en_t_i es el importe
    de la aportación / retirada en t_i (positivo = entrada de capital,
    negativo = salida).  El TWR final es el producto encadenado menos 1:

        TWR = ∏ HPR_i − 1

    Si no hay flujos externos, el TWR equivale al retorno total simple.

    Args:
        equity_curve:        Lista de ``{date: str, portfolio_value: float}``
                             ordenada cronológicamente.
        contribution_events: Lista de ``{date: str, amount: float, ...}``.
                             ``amount > 0`` = aportación, ``< 0`` = retirada.

    Returns:
        TWR como fracción decimal (ej. 0.542 = 54.2%).
    """
    if not equity_curve:
        return 0.0

    # ── Construir lookup ordenado ────────────────────────────────────────────
    eq_sorted = sorted(equity_curve, key=lambda x: x["date"])
    all_dates  = [e["date"] for e in eq_sorted]
    eq_map     = {e["date"]: float(e["portfolio_value"]) for e in eq_sorted}

    v_first = eq_map[all_dates[0]]
    v_last  = eq_map[all_dates[-1]]

    if not contribution_events:
        # Sin flujos: retorno total simple
        return float(v_last / v_first - 1) if v_first > 0 else 0.0

    # ── Agrupar flujos por fecha (varias aportaciones el mismo día se suman) ─
    flow_by_date: Dict[str, float] = {}
    for ev in contribution_events:
        d = ev["date"][:10]
        flow_by_date[d] = flow_by_date.get(d, 0.0) + float(ev["amount"])

    # ── Ordenar fechas de eventos que estén dentro del rango ────────────────
    event_dates = sorted(
        d for d in flow_by_date
        if all_dates[0] <= d <= all_dates[-1]
    )

    if not event_dates:
        return float(v_last / v_first - 1) if v_first > 0 else 0.0

    # ── Construir breakpoints: inicio + cada evento ──────────────────────────
    # El primer sub-período arranca en el inicio del backtest (flujo = 0).
    breakpoints  = [all_dates[0]] + event_dates
    break_flows  = {all_dates[0]: 0.0, **flow_by_date}

    # ── Encadenar HPR por sub-período ────────────────────────────────────────
    hpr_product = 1.0

    for i, bp_start in enumerate(breakpoints):
        # Valor al inicio del sub-período (V(t_i))
        v_start = eq_map.get(bp_start)
        if v_start is None:
            # Fecha del evento no está en la curva — usar la fecha más cercana posterior
            idx = bisect_left(all_dates, bp_start)
            if idx >= len(all_dates):
                continue
            v_start = eq_map[all_dates[idx]]

        # Flujo en t_i
        flow = break_flows.get(bp_start, 0.0)

        # Denominador del HPR
        denom = v_start + flow
        if denom <= 0:
            continue

        # Valor al final del sub-período: último día de la curva antes del
        # siguiente breakpoint; para el último sub-período, es el día final.
        if i + 1 < len(breakpoints):
            next_bp = breakpoints[i + 1]
            # Buscar el último all_dates[j] con all_dates[j] < next_bp
            idx_next = bisect_left(all_dates, next_bp)
            if idx_next == 0:
                continue  # período vacío
            v_end = eq_map[all_dates[idx_next - 1]]
        else:
            v_end = v_last

        if v_end <= 0:
            continue

        hpr_i = v_end / denom
        hpr_product *= hpr_i

    return float(hpr_product - 1.0)


def calculate_mwr(
    equity_curve: List[Dict],
    contribution_events: List[Dict],
    initial_capital: float,
) -> float:
    """
    Money-Weighted Return / TIR (tasa interna de retorno), anualizada.

    Resuelve la tasa ``r`` que hace nulo el VPN del conjunto de flujos:

        CF_0     = −capital_inicial        (inversión inicial, día 0)
        CF_i     = −amount_i               (sign flip: aportación → CF negativo)
        CF_final = +portfolio_value[-1]    (valor de salida)

        VPN(r) = Σ CF_i / (1 + r)^(días_i / 365) = 0

    Emplea ``scipy.optimize.brentq`` con intervalo ``[−0.99, 10.0]``.
    Si el solver no converge (raro cuando no hay flujos intermedios),
    hace fallback al CAGR estándar.

    Args:
        equity_curve:        Lista de ``{date: str, portfolio_value: float}``.
        contribution_events: Lista de ``{date: str, amount: float, ...}``.
        initial_capital:     Capital inicial en euros (positivo).

    Returns:
        MWR anualizado como fracción decimal (ej. 0.087 = 8.7%).
    """
    if not equity_curve or initial_capital <= 0:
        return 0.0

    from scipy.optimize import brentq  # lazy import — no añade peso si no se usa  # noqa: PLC0415

    eq_sorted   = sorted(equity_curve, key=lambda x: x["date"])
    start_str   = eq_sorted[0]["date"][:10]
    end_str     = eq_sorted[-1]["date"][:10]
    final_value = float(eq_sorted[-1]["portfolio_value"])

    t0    = _date.fromisoformat(start_str)
    t_end = _date.fromisoformat(end_str)
    total_days = max((t_end - t0).days, 1)
    years      = total_days / 365.0

    # ── Construir flujos (days_from_start, cf_amount) ────────────────────────
    cash_flows: List[tuple] = [(0, -initial_capital)]

    for ev in sorted(contribution_events, key=lambda x: x["date"]):
        ev_date = _date.fromisoformat(ev["date"][:10])
        days    = (ev_date - t0).days
        amount  = float(ev["amount"])
        # Desde la perspectiva del inversor:
        #   aportación (amount > 0) → inversor pone dinero → CF negativo
        #   retirada   (amount < 0) → inversor recibe dinero → CF positivo
        cash_flows.append((days, -amount))

    # Valor de liquidación al final
    cash_flows.append((total_days, final_value))

    # ── Función NPV ──────────────────────────────────────────────────────────
    def npv(r: float) -> float:
        return sum(
            cf / (1.0 + r) ** (d / 365.0)
            for d, cf in cash_flows
            if d >= 0
        )

    # ── Resolver con brentq ──────────────────────────────────────────────────
    try:
        lo, hi = -0.99, 10.0
        npv_lo, npv_hi = npv(lo), npv(hi)

        # Si no hay cambio de signo en el intervalo, ampliar un poco
        if npv_lo * npv_hi > 0:
            # Probar con un intervalo más pequeño (avoid overflow at r=10)
            hi = 5.0
            npv_hi = npv(hi)
        if npv_lo * npv_hi > 0:
            raise ValueError("No se encontró cambio de signo en el intervalo de búsqueda.")

        mwr = float(brentq(npv, lo, hi, xtol=1e-9, maxiter=1000))
        return mwr

    except Exception as exc:
        logger.debug("brentq no convergió (%s); usando CAGR como fallback.", exc)
        # Fallback: CAGR simple
        ratio = final_value / initial_capital
        if ratio <= 0:
            return -1.0
        return float(ratio ** (1.0 / years) - 1.0)
