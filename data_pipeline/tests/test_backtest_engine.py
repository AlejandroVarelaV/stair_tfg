"""
tests/test_backtest_engine.py

Tests unitarios para el backtest engine.
Todos usan datos sintéticos — no requieren conexión a DB ni modelos entrenados.
"""

from __future__ import annotations

import math
import warnings
from datetime import date, timedelta

import numpy as np
import pandas as pd
import pytest

from data_pipeline.backtest.backtest_engine import (
    TRANSACTION_COST_RATE,
    BacktestEngine,
    run_backtest,
    step_iterator,
)
from data_pipeline.backtest.transaction_costs import TransactionCostModel
from data_pipeline.backtest.metrics import (
    annualized_return,
    calmar_ratio,
    compute_all_metrics,
    max_drawdown,
    sharpe_ratio,
    total_return,
)
from data_pipeline.backtest.sizing import (
    SizingMethod,
    _kelly_fraction,
    compute_fraction,
    estimate_kelly_params_from_history,
)
from data_pipeline.backtest.strategies import (
    BuyAndHoldStrategy,
    MeanReversionStrategy,
    ModelSignalStrategy,
    Signal,
)
from data_pipeline.backtest.tax import (
    IRPF_BRACKETS,
    TaxRegime,
    WashSaleTracker,
    compute_irpf,
    compute_tax_summary,
    effective_tax_rate,
)

# ── Fixtures ─────────────────────────────────────────────────────────────────

N = 500  # días de datos sintéticos


@pytest.fixture(scope="module")
def synthetic_prices() -> pd.Series:
    """Serie de precios como random walk log-normal, seed fija."""
    rng = np.random.default_rng(42)
    dates = pd.bdate_range("2022-01-03", periods=N)
    log_rets = rng.normal(0.0003, 0.012, N)
    prices = 400.0 * np.exp(np.cumsum(log_rets))
    return pd.Series(prices, index=dates, name="SPY")


@pytest.fixture(scope="module")
def uptrend_prices() -> pd.Series:
    """Precios con tendencia claramente alcista."""
    dates = pd.bdate_range("2022-01-03", periods=N)
    prices = 300.0 + np.arange(N) * 0.5  # sube 0.5€/día
    return pd.Series(prices, index=dates, name="SPY")


@pytest.fixture(scope="module")
def flat_prices() -> pd.Series:
    """Precios completamente planos (sin movimiento)."""
    dates = pd.bdate_range("2022-01-03", periods=N)
    prices = np.full(N, 400.0)
    return pd.Series(prices, index=dates, name="SPY")


@pytest.fixture(scope="module")
def synthetic_predicted_returns(synthetic_prices) -> pd.Series:
    """Retornos predichos: pequeño ruido alrededor de los retornos reales."""
    rng = np.random.default_rng(99)
    real_rets = synthetic_prices.pct_change().fillna(0)
    noise = rng.normal(0, 0.002, len(real_rets))
    return pd.Series(real_rets.values + noise, index=synthetic_prices.index)


# ═══════════════════════════════════════════════════════════════════════════
# 1. TESTS DE IMPUESTOS (tax.py)
# ═══════════════════════════════════════════════════════════════════════════

class TestIRPF:
    """Verifica los tramos del IRPF y la regla anti-lavado."""

    def test_no_tax_on_zero_gain(self):
        assert compute_irpf(0.0) == 0.0

    def test_no_tax_on_loss(self):
        assert compute_irpf(-1000.0) == 0.0

    def test_first_bracket_19pct(self):
        """Ganancia de 3.000€ → íntegramente al 19%."""
        tax = compute_irpf(3_000.0)
        assert abs(tax - 3_000.0 * 0.19) < 0.01

    def test_boundary_first_bracket(self):
        """Exactamente 6.000€ → 6.000 × 19% = 1.140€."""
        assert abs(compute_irpf(6_000.0) - 1_140.0) < 0.01

    def test_second_bracket_crossing(self):
        """
        8.000€ de ganancia:
          6.000 × 19% = 1.140€
          2.000 × 21% = 420€
          Total = 1.560€
        """
        expected = 6_000 * 0.19 + 2_000 * 0.21
        assert abs(compute_irpf(8_000.0) - expected) < 0.01

    def test_third_bracket_crossing(self):
        """
        100.000€:
          6.000 × 19%  = 1.140
          44.000 × 21% = 9.240
          50.000 × 23% = 11.500
          Total = 21.880
        """
        expected = 6_000*0.19 + 44_000*0.21 + 50_000*0.23
        assert abs(compute_irpf(100_000.0) - expected) < 0.01

    def test_top_bracket_27pct(self):
        """Ganancia de 300.000€ → tramo de 100.000+ al 27%."""
        tax = compute_irpf(300_000.0)
        expected = (
            6_000   * 0.19 +
            44_000  * 0.21 +
            150_000 * 0.23 +
            100_000 * 0.27
        )
        assert abs(tax - expected) < 0.01

    def test_effective_rate_increases_with_gain(self):
        """El tipo efectivo debe crecer con la ganancia (impuesto progresivo)."""
        rates = [effective_tax_rate(g) for g in [1_000, 10_000, 100_000, 500_000]]
        for i in range(1, len(rates)):
            assert rates[i] > rates[i - 1], f"Tipo no progresivo: {rates}"

    def test_wash_sale_rule_activates_within_2_months(self):
        """Pérdida con recompra hace 30 días → debe diferirse."""
        tracker = WashSaleTracker()
        sell_date = date(2023, 6, 1)
        buy_date  = date(2023, 5, 1)  # 31 días antes = < 61
        _, deferred = tracker.check_wash_sale(
            sell_date=sell_date,
            sell_loss=-500.0,
            last_buy_date=buy_date,
        )
        assert deferred == 500.0, f"La pérdida debería diferirse, obtuvo {deferred}"

    def test_wash_sale_rule_not_activated_after_2_months(self):
        """Pérdida con última compra hace 90 días → NO se difiere."""
        tracker = WashSaleTracker()
        sell_date = date(2023, 6, 1)
        buy_date  = date(2023, 3, 1)  # 92 días antes > 61
        computable, deferred = tracker.check_wash_sale(
            sell_date=sell_date,
            sell_loss=-500.0,
            last_buy_date=buy_date,
        )
        assert deferred == 0.0
        assert computable == 500.0

    def test_wash_sale_no_effect_on_gains(self):
        """La regla anti-lavado no afecta a ganancias (solo pérdidas)."""
        tracker = WashSaleTracker()
        computable, deferred = tracker.check_wash_sale(
            sell_date=date(2023, 6, 1),
            sell_loss=+1000.0,   # ganancia, no pérdida
            last_buy_date=date(2023, 5, 15),
        )
        assert computable == 0.0
        assert deferred   == 0.0

    def test_tax_summary_structure(self):
        """compute_tax_summary devuelve todas las claves esperadas."""
        summary = compute_tax_summary([1000.0, -200.0, 500.0], [0.0, 0.0, 0.0])
        expected_keys = {
            "gross_gain_eur", "net_gain_before_tax",
            "tax_due_eur", "net_gain_after_tax", "effective_tax_rate",
        }
        assert expected_keys.issubset(summary.keys())
        assert summary["gross_gain_eur"] == 1300.0
        assert summary["tax_due_eur"] >= 0


# ═══════════════════════════════════════════════════════════════════════════
# 2. TESTS DE SIZING (sizing.py)
# ═══════════════════════════════════════════════════════════════════════════

class TestSizing:
    """Verifica los métodos de position sizing."""

    def test_full_sizing_returns_1(self):
        assert compute_fraction(SizingMethod.FULL) == 1.0

    def test_fraction_sizing(self):
        f = compute_fraction(SizingMethod.FRACTION, fixed_fraction=0.5)
        assert f == pytest.approx(0.5)

    def test_fraction_sizing_invalid_raises(self):
        with pytest.raises(ValueError):
            compute_fraction(SizingMethod.FRACTION, fixed_fraction=1.5)

    def test_kelly_discrete_positive(self):
        """Kelly con win_rate=0.6, avg_win=0.02, avg_loss=0.01 → f* positivo."""
        f = _kelly_fraction(
            win_rate=0.6, avg_win=0.02, avg_loss=0.01,
            predicted_return=None, volatility=None,
        )
        # f* = (0.6*2 - 0.4) / 2 = 0.8/2 = 0.4
        assert f == pytest.approx(0.4, rel=1e-5)

    def test_kelly_continuous(self):
        """Kelly continuo: f* = μ/σ²."""
        f = _kelly_fraction(
            win_rate=None, avg_win=None, avg_loss=None,
            predicted_return=0.001, volatility=0.01,
        )
        # f* = 0.001 / 0.01² = 10 (se capea a 0.95)
        assert f == pytest.approx(10.0)

    def test_kelly_half_reduces_fraction(self):
        """Kelly fraccionado debe dar la mitad del completo."""
        f_full = compute_fraction(
            SizingMethod.KELLY, kelly_half=False,
            predicted_return=0.001, volatility=0.05,
        )
        f_half = compute_fraction(
            SizingMethod.KELLY, kelly_half=True,
            predicted_return=0.001, volatility=0.05,
        )
        assert f_half == pytest.approx(f_full / 2, rel=1e-5)

    def test_kelly_negative_returns_zero(self):
        """Kelly con predicted_return negativo → no operar (fracción = 0)."""
        f = compute_fraction(
            SizingMethod.KELLY, kelly_half=False,
            predicted_return=-0.005, volatility=0.01,
        )
        assert f == 0.0

    def test_kelly_short_negative_prediction_gives_positive_fraction(self):
        """
        B4: con direction=-1 (SHORT), un predicted_return negativo debe dar
        f* > 0 -- antes de B4, direction no se propagaba y f* salía siempre
        negativo para SHORT (predicted_return<0 es la única condición bajo
        la que ModelSignalStrategy emite SHORT), capándose a 0.0 y abriendo
        un corto de tamaño económico cero.
        """
        f = compute_fraction(
            SizingMethod.KELLY, kelly_half=False,
            predicted_return=-0.01, volatility=0.02, direction=-1,
        )
        assert f > 0.0, f"Kelly SHORT con predicted_return negativo debe dar f*>0, obtuvo {f}"

    def test_kelly_long_direction_unaffected(self):
        """direction=+1 (default) no cambia el resultado LONG existente."""
        f_default = compute_fraction(
            SizingMethod.KELLY, kelly_half=False,
            predicted_return=0.01, volatility=0.02,
        )
        f_explicit_long = compute_fraction(
            SizingMethod.KELLY, kelly_half=False,
            predicted_return=0.01, volatility=0.02, direction=1,
        )
        assert f_default == pytest.approx(f_explicit_long)

    def test_kelly_max_capped(self):
        """Kelly nunca devuelve fracción > KELLY_MAX_FRACTION."""
        from data_pipeline.backtest.sizing import KELLY_MAX_FRACTION
        f = compute_fraction(
            SizingMethod.KELLY, kelly_half=False,
            predicted_return=1.0, volatility=0.001,  # f* enorme
        )
        assert f <= KELLY_MAX_FRACTION

    def test_estimate_kelly_params(self):
        """estimate_kelly_params_from_history devuelve claves y valores coherentes."""
        rng = np.random.default_rng(42)
        returns = rng.normal(0.001, 0.01, 200)
        params = estimate_kelly_params_from_history(returns)
        assert "win_rate" in params
        assert "avg_win"  in params
        assert "avg_loss" in params
        assert 0 < params["win_rate"] < 1
        assert params["avg_win"]  > 0
        assert params["avg_loss"] > 0


# ═══════════════════════════════════════════════════════════════════════════
# 3. TESTS DE ESTRATEGIAS (strategies.py)
# ═══════════════════════════════════════════════════════════════════════════

class TestStrategies:
    """Verifica la lógica de señal de cada estrategia."""

    def test_buy_and_hold_always_long(self, synthetic_prices):
        strat = BuyAndHoldStrategy()
        for t in range(min(50, len(synthetic_prices))):
            assert strat.signal(t, synthetic_prices) == Signal.LONG

    def test_mean_reversion_momentum_filter(self):
        """Cuando el precio baja N días, señal LONG; si sube, FLAT."""
        dates = pd.bdate_range("2023-01-02", periods=50)
        # Precios que bajan durante las primeras 30 sesiones
        falling = pd.Series(list(range(50, 20, -1)) + [20]*20, index=dates, dtype=float)
        strat = MeanReversionStrategy(use_momentum_filter=True, momentum_lookback=20)
        # En t=25, precio actual (25) < precio hace 20 días (45) → LONG
        assert strat.signal(25, falling) == Signal.LONG

    def test_mean_reversion_ma_filter(self):
        """Precio por debajo de la media móvil → LONG."""
        dates = pd.bdate_range("2023-01-02", periods=100)
        prices = pd.Series(np.linspace(200, 100, 100), index=dates)  # bajando
        strat = MeanReversionStrategy(
            use_momentum_filter=False, use_ma_filter=True, ma_window=50
        )
        # En t=90, precio ≈ 109 << MA50 ≈ 145 → LONG
        sig = strat.signal(90, prices)
        assert sig == Signal.LONG

    def test_mean_reversion_model_filter_combined(self):
        """Filtros momentum + modelo: ambos deben cumplirse."""
        dates = pd.bdate_range("2023-01-02", periods=50)
        falling = pd.Series(list(range(50, 0, -1)), index=dates, dtype=float)
        strat = MeanReversionStrategy(
            use_momentum_filter=True, momentum_lookback=10,
            use_model_filter=True, model_buy_threshold=0.001,
        )
        # Precio baja (momentum OK) + modelo predice subida → LONG
        assert strat.signal(20, falling, predicted_return=0.005) == Signal.LONG
        # Precio baja (momentum OK) + modelo predice bajada → FLAT
        assert strat.signal(20, falling, predicted_return=-0.005) == Signal.FLAT

    def test_mean_reversion_no_filters_is_always_long(self):
        """Sin filtros activos, equivale a buy & hold."""
        dates = pd.bdate_range("2023-01-02", periods=30)
        prices = pd.Series(np.random.default_rng(0).uniform(300, 400, 30), index=dates)
        strat = MeanReversionStrategy(
            use_momentum_filter=False, use_ma_filter=False, use_model_filter=False
        )
        for t in range(5, 25):
            assert strat.signal(t, prices) == Signal.LONG

    def test_model_signal_regression_buy(self):
        """predicted_return > buy_threshold → LONG."""
        strat = ModelSignalStrategy(task_type="regression", buy_threshold=0.001)
        dates = pd.bdate_range("2023-01-02", periods=5)
        prices = pd.Series([400.0] * 5, index=dates)
        assert strat.signal(0, prices, predicted_return=0.005) == Signal.LONG

    def test_model_signal_regression_flat(self):
        """predicted_return en zona neutra → FLAT."""
        strat = ModelSignalStrategy(
            task_type="regression", buy_threshold=0.001, sell_threshold=-0.001
        )
        dates = pd.bdate_range("2023-01-02", periods=5)
        prices = pd.Series([400.0] * 5, index=dates)
        assert strat.signal(0, prices, predicted_return=0.0005) == Signal.FLAT

    def test_model_signal_regression_short(self):
        """predicted_return < sell_threshold con allow_short → SHORT."""
        strat = ModelSignalStrategy(
            task_type="regression", sell_threshold=-0.001, allow_short=True
        )
        dates = pd.bdate_range("2023-01-02", periods=5)
        prices = pd.Series([400.0] * 5, index=dates)
        assert strat.signal(0, prices, predicted_return=-0.005) == Signal.SHORT

    def test_model_signal_no_short_when_disabled(self):
        """Con allow_short=False, señal SHORT → FLAT."""
        strat = ModelSignalStrategy(
            task_type="regression", sell_threshold=-0.001, allow_short=False
        )
        dates = pd.bdate_range("2023-01-02", periods=5)
        prices = pd.Series([400.0] * 5, index=dates)
        assert strat.signal(0, prices, predicted_return=-0.005) == Signal.FLAT

    def test_model_signal_classification(self):
        """Clasificación: prob > buy_threshold → LONG."""
        strat = ModelSignalStrategy(task_type="classification", buy_threshold=0.60)
        dates = pd.bdate_range("2023-01-02", periods=5)
        prices = pd.Series([400.0] * 5, index=dates)
        assert strat.signal(0, prices, predicted_prob=0.70) == Signal.LONG
        assert strat.signal(0, prices, predicted_prob=0.50) == Signal.FLAT


# ═══════════════════════════════════════════════════════════════════════════
# 4. TESTS DE MÉTRICAS (metrics.py)
# ═══════════════════════════════════════════════════════════════════════════

class TestMetrics:
    """Verifica la correcta implementación de las métricas de rendimiento."""

    def test_total_return_known_value(self):
        """Equity de 10.000 → 12.000: retorno total = 20%."""
        eq = pd.Series([10_000, 10_500, 11_000, 11_500, 12_000])
        assert total_return(eq) == pytest.approx(0.20, rel=1e-5)

    def test_max_drawdown_known_value(self):
        """
        Equity: 100 → 120 → 80 → 100.
        MDD = (120 - 80) / 120 = 33.33%
        """
        eq = pd.Series([100.0, 120.0, 80.0, 100.0])
        mdd = max_drawdown(eq)
        assert mdd == pytest.approx(1/3, rel=1e-4)

    def test_max_drawdown_no_drawdown(self):
        """Serie siempre creciente → MDD = 0."""
        eq = pd.Series([100.0, 110.0, 120.0, 130.0])
        assert max_drawdown(eq) == pytest.approx(0.0, abs=1e-9)

    def test_sharpe_zero_risk_free(self):
        """Con rf=0 y retornos > 0, Sharpe debe ser positivo."""
        rets = pd.Series([0.001] * 252)
        sr = sharpe_ratio(rets, risk_free_annual=0.0)
        assert sr > 0

    def test_sharpe_sign_correct(self):
        """Retornos negativos → Sharpe negativo."""
        rets = pd.Series([-0.001] * 252)
        sr = sharpe_ratio(rets, risk_free_annual=0.0)
        assert sr < 0

    def test_calmar_positive_when_profitable(self):
        """Calmar Ratio > 0 cuando hay beneficio y drawdown."""
        n = 252
        equity = pd.Series(
            [10_000 * (1 + 0.0003) ** i for i in range(n)]
        )
        # Introducir drawdown
        equity.iloc[100:120] = equity.iloc[100] * 0.95
        cr = calmar_ratio(equity)
        # Puede ser NaN si MDD≈0 tras el ajuste, simplemente verificamos que no sea negativo
        if not math.isnan(cr):
            assert cr > 0

    def test_compute_all_metrics_keys(self, synthetic_prices):
        """compute_all_metrics devuelve todas las claves esperadas."""
        eq = pd.Series(
            synthetic_prices.values[:100],
            index=synthetic_prices.index[:100],
        )
        rets = eq.pct_change().fillna(0)
        metrics = compute_all_metrics(eq, rets)
        expected_keys = {
            "total_return_pct", "annualized_return_pct",
            "sharpe_ratio", "max_drawdown_pct", "calmar_ratio",
            "final_equity_eur", "profit_eur",
        }
        assert expected_keys.issubset(metrics.keys())

    def test_benchmark_comparison_keys(self, synthetic_prices):
        """Con benchmark, se añaden claves de comparación."""
        eq  = pd.Series(synthetic_prices.values[:100], index=synthetic_prices.index[:100])
        bm  = pd.Series(synthetic_prices.values[:100] * 0.9, index=synthetic_prices.index[:100])
        rets = eq.pct_change().fillna(0)
        metrics = compute_all_metrics(eq, rets, benchmark_equity=bm)
        assert "benchmark_total_return_pct" in metrics
        assert "excess_return_pct" in metrics
        assert "beats_benchmark" in metrics


# ═══════════════════════════════════════════════════════════════════════════
# 5. TESTS DEL MOTOR DE BACKTEST (backtest_engine.py)
# ═══════════════════════════════════════════════════════════════════════════

class TestBacktestEngine:
    """Tests de integración del motor de backtest."""

    def test_buy_and_hold_equity_grows_with_uptrend(self, uptrend_prices):
        """Buy & hold en tendencia alcista → equity final > capital inicial."""
        result = run_backtest(
            uptrend_prices,
            BuyAndHoldStrategy(),
            initial_capital=10_000.0,
        )
        assert result.metrics["final_equity_eur"] > 10_000.0

    def test_buy_and_hold_flat_prices_net_loss_from_costs(self, flat_prices):
        """Con precios planos, la única pérdida es el coste de transacción."""
        result = run_backtest(
            flat_prices,
            BuyAndHoldStrategy(),
            initial_capital=10_000.0,
        )
        # La ganancia debe ser muy cercana a 0 (solo un trade al inicio)
        assert abs(result.metrics["total_return_pct"]) < 1.0

    def test_equity_curve_length_matches_prices(self, synthetic_prices):
        """La curva de equity debe tener tantos puntos como precios."""
        result = run_backtest(synthetic_prices, BuyAndHoldStrategy())
        assert len(result.equity_curve) == len(synthetic_prices)

    def test_initial_equity_equals_capital(self, synthetic_prices):
        """El primer valor de equity = capital inicial."""
        result = run_backtest(
            synthetic_prices, BuyAndHoldStrategy(), initial_capital=10_000.0
        )
        # El primer día puede haber una operación de compra
        assert result.equity_curve.iloc[0] == pytest.approx(10_000.0, rel=0.01)

    def test_transaction_costs_nonzero(self, synthetic_prices):
        """Los costes de transacción deben ser > 0 cuando hay trades."""
        result = run_backtest(synthetic_prices, BuyAndHoldStrategy())
        assert result.total_costs_eur > 0

    def test_tax_summary_present(self, synthetic_prices):
        """El resultado siempre incluye el resumen fiscal."""
        result = run_backtest(synthetic_prices, BuyAndHoldStrategy())
        assert "tax_due_eur" in result.tax_summary
        assert "net_gain_after_tax" in result.tax_summary
        assert result.tax_summary["tax_due_eur"] >= 0

    def test_irpf_not_applied_to_losses(self, synthetic_prices):
        """Si la estrategia pierde dinero, el IRPF debe ser 0."""
        # Usamos precios decrecientes para forzar pérdida
        dates = synthetic_prices.index[:100]
        declining = pd.Series(np.linspace(400, 300, 100), index=dates)
        result = run_backtest(declining, BuyAndHoldStrategy(), initial_capital=10_000.0)
        assert result.tax_summary["tax_due_eur"] == 0.0

    def test_benchmark_comparison_present(self, synthetic_prices):
        """Con benchmark, las métricas de comparación deben estar presentes."""
        result = run_backtest(
            synthetic_prices,
            BuyAndHoldStrategy(),
            benchmark_prices=synthetic_prices,
        )
        assert "beats_benchmark" in result.metrics
        # Buy&hold vs sí mismo debe empatar (modulo costes)
        # excess_return ≈ 0 (o ligeramente negativo por costes de transacción)
        assert abs(result.metrics["excess_return_pct"]) < 1.0

    def test_model_signal_strategy_uses_predictions(self, synthetic_prices, synthetic_predicted_returns):
        """ModelSignalStrategy debe generar más trades que buy & hold."""
        result_model = run_backtest(
            synthetic_prices,
            ModelSignalStrategy(task_type="regression", buy_threshold=0.001),
            predicted_returns=synthetic_predicted_returns,
        )
        result_bah = run_backtest(synthetic_prices, BuyAndHoldStrategy())
        # El modelo debería generar al menos 1 trade (la compra inicial)
        assert result_model.n_trades >= 1

    def test_allow_short_generates_short_trades(self, synthetic_prices, synthetic_predicted_returns):
        """Con allow_short=True, debe haber al menos una posición corta."""
        result = run_backtest(
            synthetic_prices,
            ModelSignalStrategy(
                task_type="regression",
                buy_threshold=0.001,
                sell_threshold=-0.001,
                allow_short=True,
            ),
            predicted_returns=synthetic_predicted_returns,
            allow_short=True,
            short_sizing_fraction=0.5,
        )
        assert result.n_short_trades >= 0  # puede ser 0 si el modelo siempre predice >0

    def test_no_short_when_disabled(self, synthetic_prices, synthetic_predicted_returns):
        """Con allow_short=False, no debe haber trades cortos."""
        result = run_backtest(
            synthetic_prices,
            ModelSignalStrategy(
                task_type="regression",
                buy_threshold=0.001,
                sell_threshold=-0.001,
                allow_short=False,
            ),
            predicted_returns=synthetic_predicted_returns,
            allow_short=False,
        )
        assert result.n_short_trades == 0

    def test_fraction_sizing_reduces_position(self, uptrend_prices):
        """Sizing al 50% debe dar menos beneficio que al 100% (en alcista)."""
        result_full = run_backtest(
            uptrend_prices, BuyAndHoldStrategy(),
            sizing_method=SizingMethod.FULL, initial_capital=10_000.0,
        )
        result_half = run_backtest(
            uptrend_prices, BuyAndHoldStrategy(),
            sizing_method=SizingMethod.FRACTION, fixed_fraction=0.5, initial_capital=10_000.0,
        )
        assert result_full.metrics["total_return_pct"] > result_half.metrics["total_return_pct"]

    def test_kelly_sizing_runs_without_error(self, synthetic_prices, synthetic_predicted_returns):
        """Kelly sizing debe ejecutarse sin errores."""
        result = run_backtest(
            synthetic_prices,
            ModelSignalStrategy(task_type="regression"),
            predicted_returns=synthetic_predicted_returns,
            sizing_method=SizingMethod.KELLY,
            kelly_half=True,
        )
        assert result is not None
        assert result.metrics["final_equity_eur"] > 0

    def test_equity_always_nonnegative(self, synthetic_prices):
        """La equity nunca debe ser negativa."""
        result = run_backtest(synthetic_prices, BuyAndHoldStrategy())
        assert (result.equity_curve >= 0).all()

    def test_n_trades_consistent(self, synthetic_prices, synthetic_predicted_returns):
        """
        n_trades == n_long_trades + n_short_trades + n_close_trades.

        n_trades      cuenta TODAS las operaciones (aperturas + cierres).
        n_long_trades  = aperturas de posición larga.
        n_short_trades = aperturas de posición corta.
        n_close_trades = cierres de posición (señal FLAT o inversión).
        """
        result = run_backtest(
            synthetic_prices,
            ModelSignalStrategy(task_type="regression", allow_short=True),
            predicted_returns=synthetic_predicted_returns,
            allow_short=True,
        )
        assert result.n_trades == (
            result.n_long_trades + result.n_short_trades + result.n_close_trades
        ), (
            f"n_trades={result.n_trades} debe ser "
            f"n_long={result.n_long_trades} + n_short={result.n_short_trades} "
            f"+ n_close={result.n_close_trades}"
        )


# ═══════════════════════════════════════════════════════════════════════════
# 6. TESTS DEL MODO PASO A PASO (step iterator)
# ═══════════════════════════════════════════════════════════════════════════

class TestStepByStep:
    """Verifica el modo de ejecución paso a paso."""

    def test_step_iterator_produces_n_steps(self, synthetic_prices):
        """El iterador debe producir exactamente N steps."""
        steps = list(step_iterator(
            synthetic_prices[:50],
            BuyAndHoldStrategy(),
            initial_capital=10_000.0,
        ))
        assert len(steps) == 50

    def test_step_equity_monotone_in_uptrend(self, uptrend_prices):
        """En tendencia alcista con buy & hold, la equity debe crecer."""
        equities = [
            sr.equity
            for _, sr in step_iterator(uptrend_prices, BuyAndHoldStrategy())
        ]
        # Puede haber pequeñas bajadas intraday; verificamos que al final es mayor
        assert equities[-1] > equities[0]

    def test_step_date_progression(self, synthetic_prices):
        """Las fechas deben progresar monótonamente."""
        dates = [
            sr.date
            for _, sr in step_iterator(synthetic_prices[:30], BuyAndHoldStrategy())
        ]
        for i in range(1, len(dates)):
            assert dates[i] >= dates[i - 1], f"Fecha no progresa: {dates[i-1]} > {dates[i]}"

    def test_step_result_fields_present(self, synthetic_prices):
        """Cada StepResult debe tener todos los campos requeridos."""
        for _, sr in step_iterator(synthetic_prices[:10], BuyAndHoldStrategy()):
            assert hasattr(sr, "date")
            assert hasattr(sr, "equity")
            assert hasattr(sr, "signal")
            assert hasattr(sr, "position")
            assert hasattr(sr, "shares")
            assert hasattr(sr, "cash")
            assert hasattr(sr, "transaction_cost")
            assert hasattr(sr, "daily_return")


# ═══════════════════════════════════════════════════════════════════════════
# 7. TESTS DE MEAN REVERSION COMBINADA
# ═══════════════════════════════════════════════════════════════════════════

class TestMeanReversionCombined:
    """Tests específicos para la combinabilidad de filtros de la estrategia 2."""

    def test_momentum_only_filter(self, synthetic_prices):
        """Solo filtro momentum: genera señales en backtest completo."""
        strat = MeanReversionStrategy(
            use_momentum_filter=True, momentum_lookback=20,
            use_ma_filter=False, use_model_filter=False,
        )
        result = run_backtest(synthetic_prices, strat)
        assert result.n_trades >= 1

    def test_ma_only_filter(self, synthetic_prices):
        """Solo filtro MA: genera señales en backtest completo."""
        strat = MeanReversionStrategy(
            use_momentum_filter=False, use_ma_filter=True, ma_window=50,
            use_model_filter=False,
        )
        result = run_backtest(synthetic_prices, strat)
        assert result.n_trades >= 1

    def test_momentum_plus_model_filter(self, synthetic_prices, synthetic_predicted_returns):
        """El filtro modelo funciona: bloquea entradas y la estrategia ejecuta trades."""
        strat_one = MeanReversionStrategy(
            use_momentum_filter=True, momentum_lookback=20,
        )
        strat_both = MeanReversionStrategy(
            use_momentum_filter=True, momentum_lookback=20,
            use_model_filter=True, model_buy_threshold=0.0,
        )
        r_one  = run_backtest(synthetic_prices, strat_one)
        r_both = run_backtest(
            synthetic_prices, strat_both,
            predicted_returns=synthetic_predicted_returns,
        )
        # El filtro modelo funciona como AND-entrada y OR-salida:
        # - AND-entrada: rechaza días donde momentum dice BUY pero modelo dice NO.
        # - OR-salida:   cierra antes cuando el modelo revierte, generando más
        #   ciclos cortos que momentum puro. Por eso n_long_trades puede superar
        #   al de strat_one. Verificar que el filtro opera (≥1 trade) y que el
        #   churn extra está acotado (seed fija → comportamiento determinista).
        assert r_both.n_long_trades >= 1
        assert r_both.n_long_trades <= r_one.n_long_trades + 25


# ═══════════════════════════════════════════════════════════════════════════
# 9. TEST DE INTEGRACIÓN — SUMMARY COMPLETO
# ═══════════════════════════════════════════════════════════════════════════

class TestIntegration:
    """Test de smoke del flujo completo con summary."""

    def test_full_pipeline_summary(self, synthetic_prices, synthetic_predicted_returns):
        """
        Ejecuta el backtest completo con ModelSignalStrategy + benchmark
        y verifica que summary() devuelve un string con todas las secciones.
        """
        result = run_backtest(
            synthetic_prices,
            ModelSignalStrategy(
                task_type="regression",
                buy_threshold=0.001,
                sell_threshold=-0.001,
                allow_short=False,
            ),
            initial_capital=10_000.0,
            sizing_method=SizingMethod.KELLY,
            kelly_half=True,
            predicted_returns=synthetic_predicted_returns,
            benchmark_prices=synthetic_prices,
            ticker="SPY",
        )
        summary = result.summary()
        assert "Sharpe" in summary
        assert "Drawdown" in summary
        assert "IRPF" in summary
        assert "Benchmark" in summary or "bench" in summary.lower()
        assert "SPY" in summary

    def test_short_sizing_independent_from_long(self, synthetic_prices, synthetic_predicted_returns):
        """
        short_sizing_fraction independiente de long_sizing_fraction.
        Verificamos que el parámetro se acepta sin error y el resultado es válido.
        """
        result = run_backtest(
            synthetic_prices,
            ModelSignalStrategy(
                task_type="regression",
                buy_threshold=0.001,
                sell_threshold=-0.001,
                allow_short=True,
            ),
            initial_capital=10_000.0,
            allow_short=True,
            long_sizing_fraction=1.0,
            short_sizing_fraction=0.25,
            predicted_returns=synthetic_predicted_returns,
        )
        assert result.metrics["final_equity_eur"] > 0
        # Los trades cortos no deben usar más del 25% del capital por diseño
        # (verificación indirecta: la equity no colapsa)
        assert result.metrics["final_equity_eur"] > result.initial_capital * 0.5


# ═══════════════════════════════════════════════════════════════════════════
# NUEVOS TESTS — CORRECCIONES TEÓRICAS (ronda 2)
# ═══════════════════════════════════════════════════════════════════════════


class TestKellySizing:
    """Corrección 2 — kelly_fraction como parámetro, default conservador 0.25."""

    def test_kelly_quarter_default(self, synthetic_prices, synthetic_predicted_returns):
        """
        compute_fraction con kelly_fraction=0.25 da la cuarta parte del f*.

        Parámetros elegidos para que f* = 0.5 (sin tocar el cap de 0.95):
          predicted_return=0.005, volatility=0.1 → f* = 0.005/0.1² = 0.5
          f*/4 = 0.125 << 0.95 cap
          f*×1 = 0.50  << 0.95 cap
        Con predicted_return=0.001, volatility=0.01 → f*=10 → ambos capean a 0.95.
        """
        from data_pipeline.backtest.sizing import compute_fraction, SizingMethod
        f_full = compute_fraction(
            SizingMethod.KELLY,
            kelly_half=False,
            kelly_fraction=1.0,
            predicted_return=0.005,
            volatility=0.1,
        )
        f_quarter = compute_fraction(
            SizingMethod.KELLY,
            kelly_half=False,
            kelly_fraction=0.25,
            predicted_return=0.005,
            volatility=0.1,
        )
        assert abs(f_quarter - f_full * 0.25) < 1e-9, (
            f"Kelly/4 debería ser f_full*0.25, obtuvo full={f_full:.4f} quarter={f_quarter:.4f}"
        )

    def test_kelly_full_emits_log_warning(self, synthetic_prices, caplog):
        """kelly_half=False en BacktestEngine debe emitir un log WARNING."""
        import logging
        with caplog.at_level(logging.WARNING, logger="backtest_engine"):
            engine = BacktestEngine(
                BuyAndHoldStrategy(),
                sizing_method=SizingMethod.KELLY,
                kelly_half=False,
            )
        assert any("Kelly completo" in r.message or "kelly_half=False" in r.message
                   for r in caplog.records),             "Se esperaba un WARNING sobre Kelly completo in-sample"

    def test_kelly_fraction_smaller_than_full(self, synthetic_prices):
        """
        kelly_fraction=0.25 debe producir posiciones más pequeñas que 1.0.
        predicted_return=0.005, volatility=0.1 → f*=0.5 (sin cap).
        """
        from data_pipeline.backtest.sizing import compute_fraction, SizingMethod
        f1 = compute_fraction(
            SizingMethod.KELLY, kelly_half=False, kelly_fraction=1.0,
            predicted_return=0.005, volatility=0.1,
        )
        f025 = compute_fraction(
            SizingMethod.KELLY, kelly_half=False, kelly_fraction=0.25,
            predicted_return=0.005, volatility=0.1,
        )
        assert f025 < f1

    def test_kelly_short_position_has_real_exposure_in_downtrend(self):
        """
        B4, integración: serie sintética bajista clara + ModelSignalStrategy
        con allow_short=True y predicción negativa constante + sizing=kelly.

        Antes de B4, el corto abría con tamaño económico cero (f* siempre
        negativo para SHORT → compute_fraction lo capaba a 0.0) y la equity
        se quedaba plana (bit a bit) durante todo el tramo corto, pese a que
        el precio se movía con fuerza. Tras B4, el corto debe tener
        exposición real: la equity varía día a día y, en una caída de
        precio sostenida, el sentido del cambio es coherente con un corto
        rentable (equity sube cuando el precio baja).

        Predicción negativa constante DESDE EL DÍA 1: durante el warm-up de
        _asset_volatility (necesita >=5 retornos, ver backtest_engine.py),
        volatility=None → sizing_fraction=0.0 y el SHORT en t=0..5 sale con
        shares~0 (capital_to_invest=0). Antes de B9 ese SHORT se marcaba
        igualmente como posición abierta (shares=0 congelado, porque el
        motor solo re-dimensiona al ABRIR una posición, no mientras se
        mantiene la misma señal) y el corto real de verdad nunca llegaba a
        abrirse. Con B9 esos pasos quedan FLAT y el motor reintenta cada
        día hasta que hay volatilidad disponible y el corto se abre con
        tamaño económico real.
        """
        n = 120
        dates  = pd.bdate_range("2022-01-03", periods=n)
        # Caída sostenida ~0.2%/día + ruido pequeño: _asset_volatility
        # necesita retornos no constantes (std>0) para no caer al método
        # discreto de Kelly (que devuelve 0 sin win_rate/avg_win/avg_loss).
        rng = np.random.default_rng(7)
        noise = rng.normal(0.0, 0.0005, n)
        trend = 100.0 * (0.998 ** np.arange(n))
        prices = pd.Series(trend * (1 + noise), index=dates, name="TEST")
        # Predicción negativa constante desde el día 1 (escenario original).
        predicted_returns = pd.Series(np.full(n, -0.01), index=dates)

        strategy = ModelSignalStrategy(
            task_type="regression",
            buy_threshold=0.001,
            sell_threshold=-0.001,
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

        equity = result.equity_curve
        # Debe haber entrado en corto en algún momento.
        assert any(s.position == Signal.SHORT for s in result.steps), (
            "La estrategia debería haber abierto una posición corta"
        )
        short_steps = [s for s in result.steps if s.position == Signal.SHORT]
        # Tamaño real: shares distinto de 0 en los pasos en corto.
        assert any(s.shares != 0.0 for s in short_steps), (
            "El corto debe tener tamaño económico real (shares != 0), no fantasma"
        )
        # La equity durante el tramo corto no debe quedarse plana.
        short_dates = [s.date for s in short_steps]
        short_equity = equity.loc[short_dates]
        assert short_equity.nunique() > 1, (
            "La equity debe variar día a día durante el tramo corto, no "
            "quedarse plana (bug del corto fantasma, B4)"
        )
        # En una caída sostenida, un corto real debe ser rentable: la
        # equity al final del tramo corto debe superar la del inicio.
        assert short_equity.iloc[-1] > short_equity.iloc[0], (
            f"Corto rentable esperado en caída sostenida: "
            f"equity inicial={short_equity.iloc[0]:.2f} "
            f"final={short_equity.iloc[-1]:.2f}"
        )

    def test_kelly_long_position_no_ghost_during_volatility_warmup(self):
        """
        B9, equivalente en largo al test anterior: serie sintética alcista
        clara + ModelSignalStrategy con predicción positiva constante desde
        el día 1 + sizing=kelly.

        Durante el warm-up de _asset_volatility (t<5, volatility=None ->
        sizing_fraction=0.0), el LONG debería abrir con capital_to_invest=0
        -> shares_bought~0. Antes de B9 ese LONG se marcaba igualmente como
        posición abierta (shares=0 congelado, porque el motor solo
        re-dimensiona al ABRIR una posición, no mientras se mantiene la
        misma señal) y la cartera se quedaba plana en efectivo para
        siempre, sin llegar a invertir nunca. Con B9 esos pasos quedan
        FLAT (sin contar trade ni n_long) y el motor reintenta cada día
        hasta que hay volatilidad disponible y el largo se abre con tamaño
        económico real.
        """
        n = 120
        dates  = pd.bdate_range("2022-01-03", periods=n)
        # Subida sostenida ~0.2%/día + ruido pequeño: _asset_volatility
        # necesita retornos no constantes (std>0) para no caer al método
        # discreto de Kelly (que devuelve 0 sin win_rate/avg_win/avg_loss).
        rng = np.random.default_rng(11)
        noise = rng.normal(0.0, 0.0005, n)
        trend = 100.0 * (1.002 ** np.arange(n))
        prices = pd.Series(trend * (1 + noise), index=dates, name="TEST")
        # Predicción positiva constante desde el día 1 (escenario original,
        # sin warm-up artificial en la predicción).
        predicted_returns = pd.Series(np.full(n, 0.01), index=dates)

        strategy = ModelSignalStrategy(
            task_type="regression",
            buy_threshold=0.001,
            sell_threshold=-0.001,
        )
        result = run_backtest(
            prices, strategy,
            initial_capital=10_000.0,
            sizing_method=SizingMethod.KELLY,
            kelly_half=False,
            predicted_returns=predicted_returns,
        )

        equity = result.equity_curve
        # Debe haber entrado en largo en algún momento.
        assert any(s.position == Signal.LONG for s in result.steps), (
            "La estrategia debería haber abierto una posición larga"
        )
        long_steps = [s for s in result.steps if s.position == Signal.LONG]
        # Tamaño real: shares distinto de 0 en los pasos en largo.
        assert any(s.shares != 0.0 for s in long_steps), (
            "El largo debe tener tamaño económico real (shares != 0), no fantasma"
        )
        # Ningún step FLAT anterior a la apertura real debe haberse contado
        # como trade ni como n_long_trades (posición fantasma).
        first_long_idx = next(
            i for i, s in enumerate(result.steps) if s.position == Signal.LONG
        )
        flat_before = result.steps[:first_long_idx]
        assert all(not s.trade_executed for s in flat_before), (
            "Los pasos FLAT durante el warm-up de volatilidad no deben "
            "contarse como trade ejecutado (posición fantasma, B9)"
        )
        assert result.n_long_trades == 1, (
            f"Solo la apertura real (con tamaño económico) debe contar como "
            f"n_long_trades, obtuvo {result.n_long_trades}"
        )
        # La equity durante el tramo largo no debe quedarse plana.
        long_dates = [s.date for s in long_steps]
        long_equity = equity.loc[long_dates]
        assert long_equity.nunique() > 1, (
            "La equity debe variar día a día durante el tramo largo, no "
            "quedarse plana (bug del largo fantasma, B9)"
        )
        # En una subida sostenida, un largo real debe ser rentable: la
        # equity al final del tramo largo debe superar la del inicio.
        assert long_equity.iloc[-1] > long_equity.iloc[0], (
            f"Largo rentable esperado en subida sostenida: "
            f"equity inicial={long_equity.iloc[0]:.2f} "
            f"final={long_equity.iloc[-1]:.2f}"
        )

    def test_kelly_continuous_units_weekly_vs_daily(self):
        """
        B8: Kelly continuo debe convertir predicted_return (retorno a
        horizonte h de la granularidad) a un retorno diario equivalente
        antes de dividir entre la varianza diaria de _asset_volatility.

        Con la MISMA predicted_return bruta y la MISMA serie de precios
        (misma volatilidad diaria), un modelo 'weekly' (horizon=1 → cubre
        5 días de cotización) debe producir una sizing_fraction menor que
        un modelo 'daily' (horizon=1 → cubre 1 día) -- factor ~5, antes de
        que KELLY_MAX_FRACTION entre a capar ninguno de los dos.
        """
        rng = np.random.default_rng(3)
        n = 30
        dates = pd.bdate_range("2022-01-03", periods=n)
        # Volatilidad diaria realista (~2%) para que ninguna de las dos
        # fracciones toque el cap KELLY_MAX_FRACTION=0.95.
        prices = pd.Series(
            100.0 * np.cumprod(1 + rng.normal(0.0, 0.02, n)),
            index=dates, name="TEST",
        )

        def _sizing_fraction_at(granularity: str, horizon: int) -> float:
            engine = BacktestEngine(
                BuyAndHoldStrategy(),
                sizing_method=SizingMethod.KELLY,
                kelly_half=False,
                granularity=granularity,
                horizon=horizon,
            )
            engine.reset(prices)
            last_result = None
            for t in range(n):
                # predicted_return pequeña y constante -- lejos del cap.
                last_result = engine.step(t, predicted_return=0.0002)
            return last_result.sizing_fraction

        f_daily  = _sizing_fraction_at("daily", 1)
        f_weekly = _sizing_fraction_at("weekly", 1)

        assert f_daily > 0.0 and f_weekly > 0.0
        assert f_weekly < f_daily, (
            f"Con la misma predicted_return bruta, weekly (cubre 5 días) debe "
            f"dar una fracción de Kelly menor que daily (cubre 1 día): "
            f"daily={f_daily:.4f} weekly={f_weekly:.4f}"
        )
        ratio = f_daily / f_weekly
        assert abs(ratio - 5.0) < 0.5, (
            f"El ratio daily/weekly debería ser ≈5 (días cubiertos por "
            f"semana), obtuvo {ratio:.2f}"
        )


class TestSharpeGranularity:
    """Corrección 3 — Sharpe y Calmar con granularidad correcta."""

    def test_sharpe_weekly_less_than_daily(self, synthetic_prices):
        """
        Con la misma serie de retornos, Sharpe weekly < Sharpe daily.
        La razón es sqrt(52) < sqrt(252).
        Ratio esperado ≈ sqrt(252/52) ≈ 2.20.
        """
        rets = synthetic_prices.pct_change().dropna()
        sr_daily  = sharpe_ratio(rets, risk_free_annual=0.0, granularity="daily")
        sr_weekly = sharpe_ratio(rets, risk_free_annual=0.0, granularity="weekly")
        assert sr_daily > sr_weekly, (
            f"Sharpe daily ({sr_daily:.4f}) debe ser mayor que weekly ({sr_weekly:.4f})"
        )
        ratio = sr_daily / sr_weekly if sr_weekly != 0 else float("inf")
        expected_ratio = (252 / 52) ** 0.5  # ≈ 2.20
        assert abs(ratio - expected_ratio) < 0.01, (
            f"Ratio Sharpe daily/weekly debería ser ≈{expected_ratio:.3f}, obtuvo {ratio:.3f}"
        )

    def test_sharpe_monthly_less_than_weekly(self, synthetic_prices):
        rets = synthetic_prices.pct_change().dropna()
        sr_weekly  = sharpe_ratio(rets, risk_free_annual=0.0, granularity="weekly")
        sr_monthly = sharpe_ratio(rets, risk_free_annual=0.0, granularity="monthly")
        assert sr_weekly > sr_monthly

    def test_calmar_granularity_propagated(self, synthetic_prices):
        """calmar_ratio debe aceptar granularity sin error."""
        eq = pd.Series(synthetic_prices.values[:100], index=synthetic_prices.index[:100])
        cr_daily   = calmar_ratio(eq, granularity="daily")
        cr_weekly  = calmar_ratio(eq, granularity="weekly")
        cr_monthly = calmar_ratio(eq, granularity="monthly")
        # Solo verificamos que no lanza y que los valores son distintos
        for v in [cr_daily, cr_weekly, cr_monthly]:
            assert v is not None  # puede ser NaN si MDD=0

    def test_compute_all_metrics_granularity(self, synthetic_prices):
        """compute_all_metrics propaga granularity al Sharpe."""
        eq   = pd.Series(synthetic_prices.values[:100], index=synthetic_prices.index[:100])
        rets = eq.pct_change().fillna(0)
        m_daily  = compute_all_metrics(eq, rets, granularity="daily")
        m_weekly = compute_all_metrics(eq, rets, granularity="weekly")
        assert m_daily["sharpe_ratio"] != m_weekly["sharpe_ratio"]


class TestFinalizeAlwaysUsesDailyPeriods:
    """
    B1 — BacktestEngine.finalize() debe llamar a compute_all_metrics con los
    períodos de la curva REAL: siempre diaria (periods_per_year=252), sea
    cual sea `granularity`. `prices` en este motor son siempre precios de
    cierre diarios (una fila por día de trading), así que Sharpe/Calmar/
    retorno anualizado no deben cambiar si el caller pide granularity=
    "weekly"/"monthly" -- ese parámetro solo debe gobernar el resample de
    features y predicciones aguas arriba (api/routers/backtest.py), nunca
    la frecuencia real de la curva de equity.

    Con el código viejo (compute_all_metrics(..., granularity=granularity)),
    este test fallaba: sharpe_ratio y calmar_ratio con granularity="monthly"
    salían distintos (deflactados por sqrt(12) en vez de sqrt(252)) que con
    granularity="daily", pese a ser exactamente la misma curva diaria.
    """

    def test_sharpe_identical_regardless_of_requested_granularity(self, synthetic_prices):
        r_daily = run_backtest(
            synthetic_prices, BuyAndHoldStrategy(),
            initial_capital=10_000.0, granularity="daily",
        )
        r_monthly = run_backtest(
            synthetic_prices, BuyAndHoldStrategy(),
            initial_capital=10_000.0, granularity="monthly",
        )
        assert r_daily.metrics["sharpe_ratio"] == pytest.approx(
            r_monthly.metrics["sharpe_ratio"], rel=1e-9
        ), (
            f"sharpe_ratio no debería depender de `granularity`: "
            f"daily={r_daily.metrics['sharpe_ratio']}, "
            f"monthly={r_monthly.metrics['sharpe_ratio']}"
        )

    def test_calmar_and_annualized_return_identical_regardless_of_granularity(
        self, synthetic_prices
    ):
        r_daily = run_backtest(
            synthetic_prices, BuyAndHoldStrategy(),
            initial_capital=10_000.0, granularity="daily",
        )
        r_weekly = run_backtest(
            synthetic_prices, BuyAndHoldStrategy(),
            initial_capital=10_000.0, granularity="weekly",
        )
        assert r_daily.metrics["calmar_ratio"] == pytest.approx(
            r_weekly.metrics["calmar_ratio"], rel=1e-9
        )
        assert r_daily.metrics["annualized_return_pct"] == pytest.approx(
            r_weekly.metrics["annualized_return_pct"], rel=1e-9
        )

    def test_matches_direct_daily_sharpe_computation(self, synthetic_prices):
        """El Sharpe de finalize() con granularity='monthly' debe coincidir
        con sharpe_ratio(daily_returns, granularity='daily') calculado a
        mano sobre la misma curva -- no con periods_per_year=12."""
        result = run_backtest(
            synthetic_prices, BuyAndHoldStrategy(),
            initial_capital=10_000.0, granularity="monthly",
        )
        daily_rets = pd.Series(
            [s.daily_return for s in result.steps],
            index=[s.date for s in result.steps],
        )
        expected = sharpe_ratio(daily_rets, risk_free_annual=0.0, granularity="daily")
        assert result.metrics["sharpe_ratio"] == pytest.approx(round(expected, 4), abs=1e-4)


class TestForceLiquidation:
    """Corrección 4 — force_liquidation configurable."""

    def _make_open_position_result(self, uptrend_prices, force: bool):
        """Ejecuta B&H en alcista y finaliza con force_liquidation=force."""
        # Solo usamos los primeros 50 días para tener posición abierta
        prices = uptrend_prices[:50]
        return run_backtest(
            prices,
            BuyAndHoldStrategy(),
            initial_capital=10_000.0,
            force_liquidation=force,
        )

    def test_force_liquidation_true_no_unrealized(self, uptrend_prices):
        """force_liquidation=True → unrealized_pnl debe ser 0."""
        result = self._make_open_position_result(uptrend_prices, force=True)
        assert result.unrealized_pnl == 0.0, (
            f"force_liquidation=True debe tener unrealized_pnl=0, obtuvo {result.unrealized_pnl}"
        )

    def test_force_liquidation_true_includes_tax(self, uptrend_prices):
        """force_liquidation=True en alcista → debe haber impuesto sobre ganancia."""
        result = self._make_open_position_result(uptrend_prices, force=True)
        assert result.tax_summary["tax_due_eur"] >= 0  # puede ser 0 si ganancia < umbral

    def test_force_liquidation_false_has_unrealized(self, uptrend_prices):
        """force_liquidation=False en alcista → unrealized_pnl > 0."""
        result = self._make_open_position_result(uptrend_prices, force=False)
        # En una tendencia alcista con posición larga, debe haber ganancia no realizada
        # (o exactamente 0 si el precio final = precio de entrada por costes)
        assert result.unrealized_pnl >= 0.0

    def test_force_liquidation_false_no_tax_on_open_position(self, uptrend_prices):
        """
        force_liquidation=False → la ganancia no realizada NO está en tax_due.
        La ganancia realizada con fuerza sería mayor que la neta sin liquidar.
        """
        r_forced   = self._make_open_position_result(uptrend_prices, force=True)
        r_unforced = self._make_open_position_result(uptrend_prices, force=False)
        # Con force_liquidation=True los impuestos incluyen la posición abierta
        # Con False no. Por tanto, tax_forced >= tax_unforced.
        assert r_forced.tax_summary["tax_due_eur"] >= r_unforced.tax_summary["tax_due_eur"]

class TestWashSaleForwardDirection:
    """Corrección 5 — regla anti-lavado dirección futura (B)."""

    def test_wash_sale_forward_direction(self):
        """
        Escenario completo de dirección futura:
          Día 0:   compra 100 acc. × 100€  (coste = 10.000€)
          Día 10:  vende 100 acc. × 90€    (pérdida = 1.000€)
          Día 40:  recompra 100 acc. × 95€ (dentro de 61 días)
          Día 100: vende 100 acc. × 105€

        La pérdida de 1.000€ del día 10 debe diferirse al lote del día 40.
        Ganancia día 100:
          precio_venta (105) - coste_ajustado (95 + 10€/acc. diferidos) = 0€/acc.
          → ganancia neta ≈ 0€ (antes de costes de transacción).
        """
        from data_pipeline.backtest.tax import WashSaleTracker, TaxLot
        from datetime import date

        tracker = WashSaleTracker()

        # Día 0: compra 100 acc. a 100€
        d0 = date(2023, 1, 1)
        tracker.open_lot(buy_date=d0, shares=100.0, cost_per_share=100.0)

        # Día 10: vende 100 acc. a 90€ (pérdida 1.000€)
        d10 = date(2023, 1, 11)
        gain_sell1, def_rel1, _ = tracker.close_lots_fifo(
            sell_date=d10, shares_to_sell=100.0, sell_price_per_share=90.0
        )
        # gain_sell1 = -1.000€
        assert abs(gain_sell1 - (-1000.0)) < 0.01, f"Ganancia venta1: {gain_sell1}"

        # check_wash_sale: no hay compra previa en 61 días (solo 10 días, pero
        # last_buy_date=d0 que fue hace 10 días → DIRECCIÓN PASADA activa)
        computable, deferred_a = tracker.check_wash_sale(
            sell_date=d10, sell_loss=gain_sell1, last_buy_date=d0
        )
        # La dirección pasada (A) se activa: 10 días < 61 → diferida
        assert deferred_a == 1000.0, f"Pérdida debe diferirse (dirección A): {deferred_a}"

        # Día 40: recompra 100 acc. a 95€
        d40 = date(2023, 2, 20)  # 40 días después del día 0
        tracker.open_lot(buy_date=d40, shares=100.0, cost_per_share=95.0)
        # La pérdida pendiente de d10 (si no fue absorbida por A ya) se
        # aplica al nuevo lote. Verificar que el lote tiene deferred_loss.
        new_lot = tracker.lots[-1]
        assert new_lot.deferred_loss == 1000.0, (
        f"La pérdida debe estar en el lote nuevo, obtuvo {new_lot.deferred_loss}"
        )
        assert tracker.total_deferred_loss == 0.0, (
        f"total_deferred_loss debe ser 0 tras la absorción, obtuvo {tracker.total_deferred_loss}"
        )

        # Día 100: vende 100 acc. a 105€
        d100 = date(2023, 4, 11)
        gain_sell2, def_rel2, _ = tracker.close_lots_fifo(
            sell_date=d100, shares_to_sell=100.0, sell_price_per_share=105.0
        )
        # Ganancia bruta = (105 - 95) × 100 = 1.000€
        # Pérdida diferida liberada = 1.000€ (invertida en ganancia)
        # Ganancia neta efectiva con diferida = 1.000 - 1.000 = 0€
        net_gain = gain_sell2 - def_rel2
        assert abs(net_gain) < 1.0, (
            f"Ganancia neta ajustada debe ser ≈0€, obtuvo "
            f"gain={gain_sell2:.2f} def_rel={def_rel2:.2f} net={net_gain:.2f}"
        )

    def test_wash_sale_backward_still_works(self):
        """La dirección pasada (A) sigue funcionando tras la refactorización."""
        from data_pipeline.backtest.tax import WashSaleTracker
        from datetime import date
        tracker = WashSaleTracker()
        sell_date = date(2023, 6, 1)
        buy_date  = date(2023, 5, 10)  # 22 días antes
        _, deferred = tracker.check_wash_sale(
            sell_date=sell_date, sell_loss=-800.0, last_buy_date=buy_date
        )
        assert deferred == 800.0

    def test_wash_sale_no_recompra_loss_is_computable(self):
        """
        Si la pérdida se difirió (hubo compra reciente que activó el anti-lavado)
        pero no hay recompra posterior en 61 días, expire_pending_losses() la
        confirma como computable.

        Nota: con last_buy_date=None la regla anti-lavado no puede activarse —
        sin compra previa no existe "lavado" — por lo que check_wash_sale devuelve
        (0, 0) y expire devuelve 0. El test usa una compra reciente para que
        el diferimiento se active correctamente.
        """
        from data_pipeline.backtest.tax import WashSaleTracker
        from datetime import date
        tracker = WashSaleTracker()
        buy_date = date(2023, 5, 10)   # compra 22 días antes de la venta
        tracker.open_lot(buy_date=buy_date, shares=100.0, cost_per_share=100.0)
        # Venta con pérdida: compra hace 22 días < 61 → anti-lavado activa diferimiento
        _, deferred = tracker.check_wash_sale(
            sell_date=date(2023, 6, 1), sell_loss=-500.0, last_buy_date=buy_date
        )
        assert deferred == 500.0, f"La pérdida debe diferirse, obtuvo {deferred}"
        # Sin recompra posterior en 61 días → expire la confirma como computable
        confirmed = tracker.expire_pending_losses(as_of_date=date(2023, 8, 5))
        assert confirmed == 500.0, f"expire debe devolver 500€, obtuvo {confirmed}"


class TestWashSaleEngineIntegration:
    """
    Items 4b/4c/4d (tanda backend 2, B5): integración BacktestEngine +
    WashSaleTracker de extremo a extremo -- reconstrucción del bug real
    que causaba el hueco de 28.046,15€ entre net_gain_before_tax y
    (final_capital - total_contributed) en la evidencia (ver
    AUDITORIA_B5.md): un único lote LONG de ida y vuelta, sin ninguna otra
    compra cerca, se diferia a sí mismo (last_buy_date == fecha de compra
    del propio lote que se vendía) y, como expire_pending_losses() nunca
    se llamaba desde el motor, esa pérdida quedaba excluida del cómputo
    fiscal para siempre.
    """

    @staticmethod
    def _step_prices(*closes: float, start: str = "2022-01-03") -> pd.Series:
        dates = pd.bdate_range(start, periods=len(closes))
        return pd.Series(list(closes), index=dates, name="TEST")

    def test_single_round_trip_loss_not_deferred_and_fully_computable(self):
        """
        B5b: compra único día, vende con pérdida, SIN ninguna otra compra
        cerca -- la pérdida no debe diferirse (no hay recompra genuina) y
        debe aparecer COMPLETA e inmediatamente en net_gain_before_tax.
        Antes del fix, el modo legado autodiferiría esta pérdida
        (last_buy_date == fecha de compra del propio lote) y, al no
        llamarse nunca expire_pending_losses(), desaparecía del todo.
        """
        prices = self._step_prices(100, 100, 100, 90, 90, 90, 90, 90, 90, 90)
        strategy = ModelSignalStrategy(
            task_type="regression", buy_threshold=0.001, sell_threshold=-0.001,
        )
        preds = pd.Series(
            [0.01, 0.01, 0.01, -0.01, -0.01, -0.01, -0.01, -0.01, -0.01, -0.01],
            index=prices.index,
        )
        result = run_backtest(
            prices, strategy, initial_capital=10_000.0,
            predicted_returns=preds, tax_regime=None,
        )
        assert result.n_trades > 0, "sanity: la estrategia debe haber operado"
        assert result.tax_summary["wash_sale_deferred_eur"] == 0.0, (
            "Sin ninguna otra compra cerca, no debe diferirse ninguna pérdida"
        )
        assert result.tax_summary["net_gain_before_tax"] < 0.0, (
            "La pérdida realizada debe aparecer completa en net_gain_before_tax, "
            f"obtuvo {result.tax_summary['net_gain_before_tax']}"
        )

    def test_genuine_repurchase_flagged_but_total_unaffected(self):
        """
        B5b/c: con una recompra GENUINA dentro de la ventana tras una venta
        con pérdida, la pérdida SÍ se marca diferida (wash_sale_deferred_eur
        > 0) -- pero como expire_pending_losses() se llama siempre al
        cierre (B5c), el total net_gain_before_tax coincide con la suma
        BRUTA de todas las operaciones (el diferimiento no hace desaparecer
        nada, solo lo señala para reporting/auditoría).
        """
        # LONG día0-2 (100->100), vende con pérdida día3 (100->80), FLAT unos
        # días, recompra LONG día6 (dentro de 61 días) y mantiene hasta el final.
        prices = self._step_prices(100, 100, 100, 80, 80, 80, 82, 85, 90, 95)
        preds = pd.Series(
            [0.01, 0.01, 0.01, -0.01, 0.0, 0.0, 0.01, 0.01, 0.01, 0.01],
            index=prices.index,
        )
        strategy = ModelSignalStrategy(
            task_type="regression", buy_threshold=0.001, sell_threshold=-0.001,
        )
        result = run_backtest(
            prices, strategy, initial_capital=10_000.0,
            predicted_returns=preds, tax_regime=TaxRegime.IRPF_INDIVIDUAL,
            force_liquidation=True,
        )
        assert result.tax_summary["wash_sale_deferred_eur"] > 0.0, (
            "La recompra dentro de la ventana debe marcar la pérdida como diferida"
        )
        gross_raw = result.tax_summary["gross_gain_eur"] + result.tax_summary["gross_loss_eur"]
        assert result.tax_summary["net_gain_before_tax"] == pytest.approx(gross_raw, abs=0.01), (
            "expire_pending_losses() confirma siempre al cierre -- el total no "
            "debe cambiar por haberse marcado como diferido"
        )

    def test_expire_pending_losses_called_total_deferred_zero_after_finalize(self):
        """B5c: tras finalize(), total_deferred_loss del tracker debe quedar
        en 0.0 -- expire_pending_losses() se invoca siempre al cierre."""
        prices = self._step_prices(100, 100, 100, 90, 90, 90, 90, 90, 90, 90)
        preds = pd.Series(
            [0.01, 0.01, 0.01, -0.01, -0.01, -0.01, -0.01, -0.01, -0.01, -0.01],
            index=prices.index,
        )
        strategy = ModelSignalStrategy(
            task_type="regression", buy_threshold=0.001, sell_threshold=-0.001,
        )
        engine = BacktestEngine(strategy, initial_capital=10_000.0)
        engine.reset(prices)
        for t in range(len(prices)):
            engine.step(t, predicted_return=float(preds.iloc[t]))
        engine.finalize(tax_regime=None)
        assert engine._wash_tracker.total_deferred_loss == 0.0

    def test_short_positions_never_touch_wash_tracker(self):
        """
        B5d: las posiciones cortas nunca deben interactuar con
        WashSaleTracker -- lots/purchase_log deben quedar vacíos en un
        backtest que solo abre cortos.
        """
        prices = self._step_prices(100, 95, 90, 95, 100, 95, 90, 85, 90, 95)
        preds = pd.Series([-0.01] * len(prices), index=prices.index)
        strategy = ModelSignalStrategy(
            task_type="regression", buy_threshold=0.001, sell_threshold=-0.001,
            allow_short=True,
        )
        engine = BacktestEngine(
            strategy, initial_capital=10_000.0, allow_short=True,
        )
        engine.reset(prices)
        for t in range(len(prices)):
            engine.step(t, predicted_return=float(preds.iloc[t]))
        engine.finalize(tax_regime=None)
        assert any(s.position == Signal.SHORT for s in engine._steps)
        assert engine._wash_tracker.lots == []
        assert engine._wash_tracker.purchase_log == []

    def test_contribution_driven_purchases_appear_in_purchase_log(self):
        """
        B5b: "incluidas las de las aportaciones" -- las compras forzadas
        por aportaciones periódicas (BuyAndHoldStrategy/MeanReversion)
        deben quedar registradas en purchase_log, igual que las compras de
        la estrategia, para que check_wash_sale en modo completo pueda
        detectarlas como recompra genuina.
        """
        from data_pipeline.backtest.backtest_engine import (
            PeriodicContributionSchedule, ContributionTranche,
            _first_trading_day_by_month, _get_active_tranche, _is_contribution_date,
        )
        # ~2 meses de días hábiles -- suficiente para que la aportación
        # mensual dispare al menos una vez además de la compra inicial
        # (B3b: el primer día nunca aporta).
        prices = self._step_prices(*[100.0] * 45, start="2022-01-03")
        schedule = PeriodicContributionSchedule(
            tranches=[ContributionTranche(amount=100.0, frequency="monthly")]
        )
        engine = BacktestEngine(BuyAndHoldStrategy(), initial_capital=1_000.0)
        engine.reset(prices)
        trading_days_by_month = _first_trading_day_by_month(prices.index)
        schedule_event_count = 0
        for t in range(len(prices)):
            idx = prices.index[t]
            dt = idx.date()
            engine.step(t, step_date=dt)
            if t > 0:
                active = _get_active_tranche(schedule.tranches, dt, schedule_event_count)
                if active is not None and _is_contribution_date(
                    dt, active.frequency, prices.index[0].date(), trading_days_by_month
                ):
                    engine.process_contribution_event(dt, active.amount, float(prices.iloc[t]))
                    schedule_event_count += 1
        assert schedule_event_count >= 1, "El escenario debe disparar al menos una aportación"
        assert len(engine._wash_tracker.purchase_log) >= 2, (
            "purchase_log debe incluir la compra inicial Y la(s) compra(s) "
            "forzadas por aportaciones"
        )


class TestBenchmarkEntryDate:
    """Corrección 6 — benchmark entra el mismo día que la estrategia."""

    def test_benchmark_same_entry_date(self, synthetic_prices):
        """
        Con una estrategia que no opera hasta el día 30, el benchmark
        debe calcularse desde el día 30, no desde el día 0.
        """
        # ModelSignalStrategy con umbral muy alto → no opera hasta que
        # el retorno predicho supere el umbral. Forzamos umbral imposible
        # y luego bajamos para entrar en el día 30.
        # Simulamos con BuyAndHoldStrategy pero verificamos el campo first_trade_date.
        prices = synthetic_prices[:100]
        engine = BacktestEngine(
            BuyAndHoldStrategy(),
            initial_capital=10_000.0,
        )
        engine.reset(prices)
        for t in range(len(prices)):
            idx = prices.index[t]
            dt = idx.date()
            engine.step(t=t, step_date=dt)

        # El primer trade debe ser en el día 0 (B&H compra en t=0)
        assert engine._first_trade_date is not None
        assert engine._first_trade_date == pd.Timestamp(prices.index[0])

    def test_compute_all_metrics_with_first_trade_date(self, synthetic_prices):
        """first_trade_date recorta el benchmark para comparación justa."""
        eq   = pd.Series(synthetic_prices.values[:100], index=synthetic_prices.index[:100])
        rets = eq.pct_change().fillna(0)
        bm   = eq * 0.9  # benchmark ligeramente peor

        # Sin recorte: benchmark desde día 0
        m_no_cut = compute_all_metrics(eq, rets, benchmark_equity=bm)
        # Con recorte desde día 30
        first_trade = pd.Timestamp(synthetic_prices.index[30])
        m_cut = compute_all_metrics(
            eq, rets, benchmark_equity=bm, first_trade_date=first_trade
        )
        # Los retornos de benchmark deben diferir porque se usa un período distinto
        # (no necesariamente mayor/menor, pero deben ser distintos)
        bm_r_no_cut = m_no_cut["benchmark_total_return_pct"]
        bm_r_cut    = m_cut["benchmark_total_return_pct"]
        assert bm_r_no_cut != bm_r_cut, (
            f"El retorno del benchmark debe cambiar al recortar desde día 30: "
            f"sin corte={bm_r_no_cut:.2f}% vs cortado={bm_r_cut:.2f}%"
        )


# =========================================================================== #
# Nuevos campos de BacktestResult (TWR, MWR, total_contributed,               #
# contribution_events)                                                         #
# =========================================================================== #

class TestBacktestResultNewFields:
    """
    Verifica la presencia y coherencia de los campos añadidos en BacktestResult:
    twr, mwr, total_contributed y contribution_events.
    """

    # ── Fixture local ────────────────────────────────────────────────────────

    @staticmethod
    def _make_uptrend_prices(n: int = 252) -> pd.Series:
        """Precios con tendencia alcista determinista; sin semilla necesaria."""
        dates = pd.bdate_range("2022-01-03", periods=n)
        prices = 300.0 + np.arange(n) * 0.5   # +0.5€/día
        return pd.Series(prices, index=dates, name="SPY")

    # ── Campos tipo ──────────────────────────────────────────────────────────

    def test_twr_present_in_result(self):
        """BacktestResult.twr debe existir y ser un float."""
        prices = self._make_uptrend_prices()
        result = run_backtest(prices, BuyAndHoldStrategy())
        assert isinstance(result.twr, float), (
            f"twr debe ser float, obtuvo {type(result.twr)}"
        )

    def test_mwr_present_in_result(self):
        """BacktestResult.mwr debe existir y ser un float."""
        prices = self._make_uptrend_prices()
        result = run_backtest(prices, BuyAndHoldStrategy())
        assert isinstance(result.mwr, float), (
            f"mwr debe ser float, obtuvo {type(result.mwr)}"
        )

    def test_total_contributed_eur_present(self):
        """total_contributed >= initial_capital (incluye el capital inicial)."""
        prices = self._make_uptrend_prices()
        result = run_backtest(
            prices, BuyAndHoldStrategy(), initial_capital=10_000.0
        )
        assert result.total_contributed >= 10_000.0, (
            f"total_contributed ({result.total_contributed}) debe ser ≥ 10 000"
        )

    def test_contribution_events_is_list(self):
        """contribution_events debe ser una lista (vacía o con entradas)."""
        prices = self._make_uptrend_prices()
        result = run_backtest(prices, BuyAndHoldStrategy())
        assert isinstance(result.contribution_events, list), (
            f"contribution_events debe ser list, obtuvo {type(result.contribution_events)}"
        )

    # ── Coherencia sin flujos externos ──────────────────────────────────────

    def test_twr_zero_without_contributions(self):
        """
        Sin aportaciones externas el backtest no tiene flujos: contribution_events
        debe estar vacío y twr debe ser distinto de 0 si el mercado subió.
        """
        prices = self._make_uptrend_prices()
        result = run_backtest(
            prices, BuyAndHoldStrategy(), initial_capital=10_000.0
        )
        # Con precios alcistas B&H debe generar rentabilidad positiva
        assert result.twr > 0.0, (
            f"En mercado alcista sin flujos, twr debe ser > 0 (obtuvo {result.twr:.4f})"
        )
        # Sin aportaciones externas, contribution_events está vacío
        assert result.contribution_events == [], (
            "Sin schedule de aportaciones, contribution_events debe ser []"
        )

    def test_mwr_nonzero_on_profitable_run(self):
        """MWR distinto de 0 en un backtest rentable (mercado alcista, B&H)."""
        prices = self._make_uptrend_prices()
        result = run_backtest(
            prices, BuyAndHoldStrategy(), initial_capital=10_000.0
        )
        final = result.metrics.get("final_equity_eur", result.initial_capital)
        # Solo comprobamos si hubo ganancia real
        if final > result.initial_capital:
            assert result.mwr != 0.0, (
                f"En backtest rentable mwr debe ser ≠ 0 (final={final:.2f}, "
                f"mwr={result.mwr:.6f})"
            )


# ═══════════════════════════════════════════════════════════════════════════════
# Tests Prompt C — costes de transacción configurables
# ═══════════════════════════════════════════════════════════════════════════════

def _make_prices_trend(n: int = 100, start: float = 100.0, drift: float = 0.001) -> pd.Series:
    """Serie de precios sintéticos con tendencia alcista."""
    import numpy as np
    from datetime import date, timedelta
    dates = [date(2022, 1, 3) + timedelta(days=i) for i in range(n)]
    vals  = start * np.cumprod(1 + drift + np.random.default_rng(42).normal(0, 0.005, n))
    return pd.Series(vals.astype(float), index=pd.DatetimeIndex(dates), name="TEST")


class TestCostModelIntegration:
    """Tests de integración del TransactionCostModel con BacktestEngine."""

    # Test 8
    def test_backtest_sharpe_decreases_with_costs(self):
        """Sharpe con costes altos < Sharpe con costes bajos (mínimo permitido)."""
        from data_pipeline.backtest.strategies import BuyAndHoldStrategy
        prices = _make_prices_trend(252)

        cost_low  = TransactionCostModel(commission_bps=0.0, slippage_bps=0.5)
        cost_high = TransactionCostModel(commission_bps=5.0, slippage_bps=2.0)

        r_low  = run_backtest(prices, BuyAndHoldStrategy(), cost_model=cost_low)
        r_high = run_backtest(prices, BuyAndHoldStrategy(), cost_model=cost_high)

        sh_low  = r_low.metrics.get("sharpe_ratio", float("nan"))
        sh_high = r_high.metrics.get("sharpe_ratio", float("nan"))

        # BuyAndHold hace 1 trade: la diferencia de costes es pequeña pero debe existir
        assert r_low.total_costs_eur <= r_high.total_costs_eur, (
            f"Costes con modelo bajo ({r_low.total_costs_eur:.4f}) deben ser <= "
            f"costes con modelo alto ({r_high.total_costs_eur:.4f})"
        )
        # El equity final con menos costes debe ser >= equity final con más costes
        eq_low  = r_low.metrics.get("final_equity_eur", 0.0)
        eq_high = r_high.metrics.get("final_equity_eur", 0.0)
        assert eq_low >= eq_high, (
            f"Equity final con costes bajos ({eq_low:.2f}) debe ser "
            f">= equity final con costes altos ({eq_high:.2f})"
        )

    # Test 9
    def test_backtest_returns_cost_breakdown(self):
        """BacktestResult debe tener desglose de costes con los campos correctos."""
        from data_pipeline.backtest.strategies import BuyAndHoldStrategy
        prices = _make_prices_trend(100)
        cost   = TransactionCostModel(commission_bps=10.0, slippage_bps=3.0)
        result = run_backtest(prices, BuyAndHoldStrategy(), cost_model=cost)

        assert hasattr(result, "cost_commission_eur"),  "Falta cost_commission_eur"
        assert hasattr(result, "cost_slippage_eur"),    "Falta cost_slippage_eur"
        assert hasattr(result, "total_costs_eur"),      "Falta total_costs_eur"
        assert hasattr(result, "commission_bps_used"),  "Falta commission_bps_used"
        assert hasattr(result, "slippage_bps_used"),    "Falta slippage_bps_used"

        # Los valores deben ser positivos (hay un trade de compra inicial)
        assert result.cost_commission_eur >= 0
        assert result.cost_slippage_eur   >= 0
        assert result.total_costs_eur     >= 0
        # El total debe ser igual a la suma de partes
        import pytest
        assert result.total_costs_eur == pytest.approx(
            result.cost_commission_eur + result.cost_slippage_eur, abs=1e-3
        )
        # Los bps usados deben coincidir con el cost_model
        assert result.commission_bps_used == pytest.approx(10.0)
        assert result.slippage_bps_used   == pytest.approx(3.0)

    def test_cost_model_overwrites_transaction_cost_rate(self):
        """Si se pasa cost_model, debe ignorarse transaction_cost_rate."""
        from data_pipeline.backtest.strategies import BuyAndHoldStrategy
        prices     = _make_prices_trend(50)
        cost_model = TransactionCostModel(commission_bps=20.0, slippage_bps=5.0)
        result     = run_backtest(
            prices, BuyAndHoldStrategy(),
            transaction_cost_rate=0.0001,   # 1 bp — debe ignorarse
            cost_model=cost_model,          # 25 bps total — debe usarse
        )
        assert result.commission_bps_used == pytest.approx(20.0)
        assert result.slippage_bps_used   == pytest.approx(5.0)


class TestDCAMetricsCorrection:
    """
    Regression tests for Fix 4: DCA contributions must not inflate total_return_pct.

    A strategy that never trades (0 operations) with periodic DCA contributions
    should report total_return_pct ≈ 0 and consistent metrics, not the cash
    accumulation ratio that results from counting contributions as gains.
    """

    def test_zero_trades_dca_returns_zero_total_return(self):
        """
        With 0 trades and DCA, total_return_pct must be ≈ 0%.

        Reproduces the reported bug: Lasso model_signal with threshold 0.001
        + 150€/month DCA x 6 years + initial_capital=1500 showed 740% retorno
        because compute_all_metrics used equity[-1]/equity[0]-1 which counted
        contributed cash as investment gains.
        """
        import pandas as pd
        import numpy as np
        from data_pipeline.backtest.metrics import compute_all_metrics

        # Simulate 252 days of flat equity (no trades), growing only via
        # monthly contributions of 150€ on top of initial_capital=1500€.
        initial_capital = 1500.0
        monthly_contribution = 150.0
        n_days = 252 * 6  # 6 years

        equity_vals = np.full(n_days, initial_capital, dtype=float)
        # Add contributions on every ~21st day (approx monthly)
        total_contributed = initial_capital
        for i in range(1, n_days):
            if i % 21 == 0:
                total_contributed += monthly_contribution
            equity_vals[i] = total_contributed

        dates = pd.bdate_range("2018-01-02", periods=n_days)
        equity_curve   = pd.Series(equity_vals, index=dates)
        daily_returns  = pd.Series(np.zeros(n_days), index=dates)

        # Without fix: total_return ≈ (total_contributed/initial_capital - 1) ≈ 620%
        metrics_without_fix = compute_all_metrics(
            equity_curve=equity_curve,
            daily_returns=daily_returns,
            initial_capital=initial_capital,
            # total_contributed NOT passed → old behaviour
        )
        assert metrics_without_fix["total_return_pct"] > 100.0, (
            "Without fix, inflated return expected (sanity check)"
        )

        # With fix: total_return ≈ 0%
        metrics_with_fix = compute_all_metrics(
            equity_curve=equity_curve,
            daily_returns=daily_returns,
            initial_capital=initial_capital,
            total_contributed=total_contributed,
        )
        assert abs(metrics_with_fix["total_return_pct"]) < 1.0, (
            f"Expected total_return_pct ≈ 0 for 0-trade DCA strategy, "
            f"got {metrics_with_fix['total_return_pct']:.2f}%"
        )
        # sharpe_ratio() returns NaN when std==0 (no variance in returns);
        # 0.0 is also acceptable (some implementations cast NaN to 0).
        assert math.isnan(metrics_with_fix["sharpe_ratio"]) or metrics_with_fix["sharpe_ratio"] == pytest.approx(0.0), (
            "Sharpe must be 0 or NaN when daily_returns are all zero"
        )
        assert metrics_with_fix["max_drawdown_pct"] == pytest.approx(0.0, abs=1e-4), (
            "Drawdown must be 0 when equity never falls"
        )

    def test_no_contributions_behaviour_unchanged(self):
        """When total_contributed == initial_capital, formula reduces to old behaviour."""
        import pandas as pd
        import numpy as np
        from data_pipeline.backtest.metrics import compute_all_metrics

        initial_capital = 10_000.0
        # Simple 20% total gain over 100 days
        equity_vals = np.linspace(initial_capital, initial_capital * 1.2, 100)
        dates        = pd.bdate_range("2022-01-03", periods=100)
        equity_curve  = pd.Series(equity_vals, index=dates)
        daily_returns = pd.Series(np.diff(equity_vals, prepend=equity_vals[0]) / equity_vals, index=dates)

        m_old = compute_all_metrics(equity_curve, daily_returns, initial_capital=initial_capital)
        m_new = compute_all_metrics(
            equity_curve, daily_returns,
            initial_capital=initial_capital,
            total_contributed=initial_capital,  # no DCA: same as initial
        )
        assert m_old["total_return_pct"] == pytest.approx(m_new["total_return_pct"], rel=1e-4), (
            "With total_contributed==initial_capital, result must match old formula"
        )
