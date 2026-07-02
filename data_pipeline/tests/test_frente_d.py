"""
data_pipeline/tests/test_frente_d.py
======================================
Tests de Frente D Fase 1 — capa de métricas completa.

Cubre:
  1. recall_bearish en evaluate_model (ml_contract.py)
  2. sortino_ratio (backtest/metrics.py)
  3. up_capture / down_capture (backtest/metrics.py)
  4. excess_return_net_pct en compute_all_metrics
  5. PSR — probabilistic_sharpe_ratio (metrics_sharpe.py)
  6. DSR — deflated_sharpe_ratio (metrics_sharpe.py)
  7. _compute_period_metrics con y_returns → economic metrics por régimen
  8. Backward-compat: compute_all_metrics sin nuevos parámetros
  9. Backward-compat: evaluate_model clasificación ya incluye recall_bearish

Ejecutar:
  pytest tests/test_frente_d.py -v
"""

from __future__ import annotations

import os
import sys
from typing import Dict

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from data_pipeline.backtest.metrics import (
    compute_all_metrics,
    down_capture,
    sharpe_ratio,
    sortino_ratio,
    up_capture,
)
from data_pipeline.ml.metrics_sharpe import (
    deflated_sharpe_ratio,
    probabilistic_sharpe_ratio,
)


# =========================================================================== #
# Helpers                                                                       #
# =========================================================================== #


def _equity_from_returns(returns: np.ndarray, initial: float = 10_000.0) -> pd.Series:
    """Construye curva de equity desde retornos periódicos."""
    cum = np.cumprod(1 + np.asarray(returns))
    return pd.Series(initial * cum)


def _make_strategy_returns(n: int = 252, seed: int = 42) -> tuple:
    """Genera retornos de estrategia y benchmark con drift positivo."""
    rng = np.random.default_rng(seed)
    bm   = rng.normal(0.0004, 0.012, n)   # benchmark: pequeña deriva positiva
    strat = bm + rng.normal(0.0002, 0.005, n)  # estrategia: añade alfa pequeño
    return pd.Series(strat), pd.Series(bm)


# =========================================================================== #
# 1. recall_bearish en evaluate_model                                           #
# =========================================================================== #


class TestRecallBearish:
    """Verifica que evaluate_model calcula y devuelve recall_bearish."""

    def _make_mock_clf(self, y_pred: np.ndarray):
        """Modelo minimal que devuelve un array fijo."""
        class _MockModel:
            def predict(self, X):
                return y_pred

            def predict_proba(self, X):
                return None

        return _MockModel()

    def test_recall_bearish_present_in_metrics(self):
        """evaluate_model clasificación → 'recall_bearish' en el dict."""
        from data_pipeline.ml.ml_contract import evaluate_model

        rng = np.random.default_rng(0)
        n = 80
        X_test = pd.DataFrame(rng.normal(0, 1, (n, 3)))
        y_test  = pd.Series(rng.choice([0, 1], n).astype(float))
        y_pred  = rng.choice([0, 1], n)

        model = self._make_mock_clf(y_pred)
        metrics = evaluate_model(model, X_test, y_test, task_type="classification")

        assert "recall_bearish" in metrics, "recall_bearish debe estar en el dict"
        assert 0.0 <= metrics["recall_bearish"] <= 1.0

    def test_recall_bearish_perfect_bear_detection(self):
        """Cuando el modelo predice perfectamente la clase bajista."""
        from data_pipeline.ml.ml_contract import evaluate_model

        n = 60
        y_test = pd.Series([0, 1, 0, 1] * (n // 4), dtype=float)
        y_pred = np.array([0, 1, 0, 1] * (n // 4))  # predicción perfecta

        model = self._make_mock_clf(y_pred)
        metrics = evaluate_model(
            model,
            pd.DataFrame(np.zeros((n, 2))),
            y_test,
            task_type="classification",
        )

        assert metrics["recall_bearish"] == pytest.approx(1.0, abs=1e-6)

    def test_recall_bearish_zero_when_never_predicts_bearish(self):
        """Modelo que predice siempre alcista → recall_bearish = 0."""
        from data_pipeline.ml.ml_contract import evaluate_model

        n = 60
        y_test = pd.Series([0, 1, 0, 1] * (n // 4), dtype=float)
        y_pred = np.ones(n, dtype=int)  # siempre predice 1 (alcista)

        model = self._make_mock_clf(y_pred)
        metrics = evaluate_model(
            model,
            pd.DataFrame(np.zeros((n, 2))),
            y_test,
            task_type="classification",
        )

        assert metrics["recall_bearish"] == pytest.approx(0.0, abs=1e-6)

    def test_recall_not_present_for_regression(self):
        """Para regresión, recall_bearish no debe aparecer en el dict."""
        from data_pipeline.ml.ml_contract import evaluate_model

        class _RegModel:
            def predict(self, X):
                return np.random.default_rng(0).normal(0, 0.01, len(X))

        rng = np.random.default_rng(0)
        n = 50
        X_test = pd.DataFrame(rng.normal(0, 1, (n, 2)))
        y_test  = pd.Series(rng.normal(0, 0.01, n))
        metrics = evaluate_model(_RegModel(), X_test, y_test, task_type="regression")

        assert "recall_bearish" not in metrics


# =========================================================================== #
# 2. sortino_ratio                                                               #
# =========================================================================== #


class TestSortinoRatio:
    """Tests del Sortino Ratio en backtest/metrics.py."""

    def test_positive_returns_positive_sortino(self):
        """Serie con retornos positivos → Sortino > 0."""
        rng = np.random.default_rng(7)
        returns = pd.Series(0.002 + rng.normal(0, 0.005, 252))
        sr = sortino_ratio(returns, granularity="daily")
        assert sr > 0.0, f"Sortino debería ser > 0, got {sr}"

    def test_negative_returns_negative_sortino(self):
        """Serie con retornos negativos → Sortino < 0."""
        rng = np.random.default_rng(8)
        returns = pd.Series(-0.002 + rng.normal(0, 0.005, 252))
        sr = sortino_ratio(returns, granularity="daily")
        assert sr < 0.0, f"Sortino debería ser < 0, got {sr}"

    def test_no_downside_returns_nan(self):
        """Sin retornos negativos → NaN (denominador cero)."""
        returns = pd.Series([0.001, 0.002, 0.003, 0.005])
        sr = sortino_ratio(returns)
        assert np.isnan(sr), f"Sin downside → NaN esperado, got {sr}"

    def test_sortino_greater_than_sharpe_for_positive_skew(self):
        """Para retornos con sesgo positivo (pocas caídas), Sortino > Sharpe."""
        rng = np.random.default_rng(9)
        # Mayormente positivos, con pocas caídas pequeñas
        base = rng.normal(0.003, 0.005, 252)
        returns = pd.Series(np.maximum(base, -0.002))  # flooreado en -0.2%
        srt = sortino_ratio(returns, granularity="daily")
        shp = sharpe_ratio(returns, granularity="daily")
        # Cuando las caídas son menores que la desviación completa, Sortino > Sharpe
        assert srt > shp, f"Sortino ({srt:.3f}) debería ser > Sharpe ({shp:.3f})"

    def test_insufficient_data_returns_nan(self):
        """Una sola observación → NaN."""
        sr = sortino_ratio(pd.Series([0.01]))
        assert np.isnan(sr)


# =========================================================================== #
# 3. up_capture / down_capture                                                  #
# =========================================================================== #


class TestCapturRatios:
    """Tests de up_capture y down_capture."""

    def test_perfect_strategy_up_capture_equals_1(self):
        """Estrategia = benchmark → up_capture = 1."""
        rng = np.random.default_rng(10)
        bm = pd.Series(rng.normal(0.0004, 0.01, 252))
        uc = up_capture(bm, bm)  # mismos retornos
        assert uc == pytest.approx(1.0, abs=1e-6)

    def test_perfect_strategy_down_capture_equals_1(self):
        """Estrategia = benchmark → down_capture = 1."""
        rng = np.random.default_rng(11)
        bm = pd.Series(rng.normal(-0.0004, 0.01, 252))
        dc = down_capture(bm, bm)
        assert dc == pytest.approx(1.0, abs=1e-6)

    def test_strategy_doubles_benchmark_up_capture_equals_2(self):
        """Estrategia = 2× benchmark → up_capture ≈ 2."""
        rng = np.random.default_rng(12)
        bm     = pd.Series(rng.normal(0.001, 0.01, 300))
        strat  = bm * 2.0
        uc = up_capture(strat, bm)
        assert uc == pytest.approx(2.0, abs=0.1)

    def test_defensive_strategy_down_capture_less_than_1(self):
        """Estrategia que pierde menos que benchmark en caídas → down_capture < 1."""
        rng = np.random.default_rng(13)
        bm    = pd.Series(rng.normal(-0.001, 0.01, 300))
        strat = bm * 0.5  # solo captura el 50% de las caídas
        dc = down_capture(strat, bm)
        assert dc == pytest.approx(0.5, abs=0.1)

    def test_no_up_periods_returns_nan(self):
        """Sin períodos alcistas → NaN."""
        bm    = pd.Series([-0.001] * 50)
        strat = pd.Series([0.0001] * 50)
        uc = up_capture(strat, bm)
        assert np.isnan(uc)

    def test_no_down_periods_returns_nan(self):
        """Sin períodos bajistas → NaN."""
        bm    = pd.Series([0.001] * 50)
        strat = pd.Series([0.0005] * 50)
        dc = down_capture(strat, bm)
        assert np.isnan(dc)


# =========================================================================== #
# 4. excess_return_net_pct en compute_all_metrics                               #
# =========================================================================== #


class TestExcessReturnNetPct:
    """Tests de excess_return_net_pct cuando se pasan net_gain_after_tax."""

    def _make_inputs(self, n: int = 252) -> tuple:
        rng = np.random.default_rng(42)
        returns = pd.Series(rng.normal(0.0005, 0.01, n))
        equity  = _equity_from_returns(returns.values)
        return equity, returns

    def test_excess_return_net_pct_computed(self):
        """Si se pasan net_gain_after_tax, excess_return_net_pct aparece en metrics."""
        equity, returns = self._make_inputs()
        metrics = compute_all_metrics(
            equity_curve=equity,
            daily_returns=returns,
            initial_capital=10_000.0,
            net_gain_after_tax_strategy=1_500.0,
            net_gain_after_tax_bh=1_000.0,
        )
        assert "excess_return_net_pct" in metrics
        # (1500 - 1000) / 10000 * 100 = 5.0%
        assert metrics["excess_return_net_pct"] == pytest.approx(5.0, abs=0.01)

    def test_excess_return_net_pct_absent_without_tax(self):
        """Sin net_gain_after_tax → excess_return_net_pct no aparece en metrics."""
        equity, returns = self._make_inputs()
        metrics = compute_all_metrics(
            equity_curve=equity,
            daily_returns=returns,
            initial_capital=10_000.0,
        )
        assert "excess_return_net_pct" not in metrics

    def test_sortino_present_in_compute_all_metrics(self):
        """compute_all_metrics siempre incluye sortino_ratio."""
        equity, returns = self._make_inputs()
        metrics = compute_all_metrics(
            equity_curve=equity,
            daily_returns=returns,
        )
        assert "sortino_ratio" in metrics

    def test_up_down_capture_present_with_benchmark(self):
        """up_capture y down_capture presentes cuando se pasa benchmark_equity."""
        equity, returns = self._make_inputs()
        rng = np.random.default_rng(0)
        bm_equity = _equity_from_returns(rng.normal(0.0003, 0.01, len(returns)).tolist())
        metrics = compute_all_metrics(
            equity_curve=equity,
            daily_returns=returns,
            benchmark_equity=bm_equity,
        )
        assert "up_capture" in metrics
        assert "down_capture" in metrics

    def test_backward_compat_no_new_params(self):
        """Sin nuevos params, compute_all_metrics funciona exactamente igual que antes."""
        equity, returns = self._make_inputs()
        metrics = compute_all_metrics(equity_curve=equity, daily_returns=returns)
        assert "sharpe_ratio" in metrics
        assert "max_drawdown_pct" in metrics


# =========================================================================== #
# 5. Probabilistic Sharpe Ratio (PSR)                                           #
# =========================================================================== #


class TestProbabilisticSharpeRatio:
    """Tests de PSR con valores conocidos — Bailey & López de Prado (2014)."""

    def test_psr_returns_value_in_unit_interval(self):
        """PSR siempre en [0, 1]."""
        psr = probabilistic_sharpe_ratio(sr_obs=0.5, T=100, skewness=0.0, kurtosis=3.0)
        assert 0.0 <= psr <= 1.0

    def test_psr_zero_sr_benchmark_zero_returns_near_half(self):
        """SR = 0, benchmark = 0 → PSR ≈ 0.5 (evidencia nula para ambos lados)."""
        psr = probabilistic_sharpe_ratio(sr_obs=0.0, T=100, skewness=0.0, kurtosis=3.0, sr_benchmark=0.0)
        assert psr == pytest.approx(0.5, abs=0.01)

    def test_psr_high_sr_approaches_1(self):
        """SR muy alto y muchas obs → PSR cercano a 1."""
        psr = probabilistic_sharpe_ratio(sr_obs=2.0, T=500, skewness=0.0, kurtosis=3.0)
        assert psr > 0.999

    def test_psr_negative_sr_approaches_0(self):
        """SR muy negativo → PSR cercano a 0."""
        psr = probabilistic_sharpe_ratio(sr_obs=-2.0, T=500, skewness=0.0, kurtosis=3.0)
        assert psr < 0.001

    def test_psr_known_value(self):
        """
        Valor analítico conocido: SR=0.1, T=30, skew=0, kurt=3, bench=0.
        z = 0.1 * sqrt(29) / sqrt(1 + 0.5 * 0.01)
          = 0.1 * 5.38516 / sqrt(1.005)
          = 0.538516 / 1.00250 ≈ 0.53716
        PSR = Φ(0.53716) ≈ 0.7044
        """
        from scipy.stats import norm

        sr, T, skew, kurt = 0.1, 30, 0.0, 3.0
        denom = 1.0 - skew * sr + (kurt - 1.0) / 4.0 * sr ** 2
        z_expected = sr * np.sqrt(T - 1) / np.sqrt(denom)
        psr_expected = float(norm.cdf(z_expected))

        psr = probabilistic_sharpe_ratio(sr_obs=sr, T=T, skewness=skew, kurtosis=kurt)
        assert psr == pytest.approx(psr_expected, abs=1e-6)

    def test_psr_insufficient_observations(self):
        """T <= 1 → NaN."""
        psr = probabilistic_sharpe_ratio(sr_obs=1.0, T=1, skewness=0.0, kurtosis=3.0)
        assert np.isnan(psr)

    def test_psr_negative_denom_returns_nan(self):
        """Combinación extrema de skew/kurt que hace el denominador negativo → NaN."""
        # denom = 1 - skew*sr + (kurt-1)/4*sr^2
        # Con skew=100, sr=1: denom = 1 - 100 + 0.5 = -98.5 < 0
        psr = probabilistic_sharpe_ratio(sr_obs=1.0, T=100, skewness=100.0, kurtosis=3.0)
        assert np.isnan(psr)


# =========================================================================== #
# 6. Deflated Sharpe Ratio (DSR)                                                #
# =========================================================================== #


class TestDeflatedSharpeRatio:
    """Tests de DSR con valores conocidos."""

    def test_dsr_single_trial_equals_psr_benchmark_zero(self):
        """Con n_trials=1, DSR debe ser igual a PSR con benchmark=0."""
        sr, T, skew, kurt = 0.5, 100, 0.0, 3.0
        dsr = deflated_sharpe_ratio(
            sr_obs=sr, T=T, skewness=skew, kurtosis=kurt,
            n_trials=1, sr_std_across_trials=0.2,
        )
        psr = probabilistic_sharpe_ratio(sr_obs=sr, T=T, skewness=skew, kurtosis=kurt)
        assert dsr == pytest.approx(psr, abs=1e-6)

    def test_dsr_less_than_psr_with_many_trials(self):
        """Con muchos trials, DSR < PSR (penalización por selección múltiple)."""
        sr, T, skew, kurt = 0.8, 200, 0.0, 3.0
        psr = probabilistic_sharpe_ratio(sr_obs=sr, T=T, skewness=skew, kurtosis=kurt)
        dsr = deflated_sharpe_ratio(
            sr_obs=sr, T=T, skewness=skew, kurtosis=kurt,
            n_trials=50, sr_std_across_trials=0.3,
        )
        assert dsr < psr, f"DSR ({dsr:.4f}) debe ser < PSR ({psr:.4f}) con 50 trials"

    def test_dsr_returns_in_unit_interval(self):
        """DSR siempre en [0, 1]."""
        dsr = deflated_sharpe_ratio(
            sr_obs=0.5, T=100, skewness=0.0, kurtosis=3.0,
            n_trials=20, sr_std_across_trials=0.1,
        )
        assert 0.0 <= dsr <= 1.0

    def test_dsr_more_trials_lower_value(self):
        """A mayor n_trials, menor DSR (penalización crece)."""
        kwargs = dict(sr_obs=1.0, T=252, skewness=0.0, kurtosis=3.0, sr_std_across_trials=0.2)
        dsr_10  = deflated_sharpe_ratio(n_trials=10,  **kwargs)
        dsr_100 = deflated_sharpe_ratio(n_trials=100, **kwargs)
        assert dsr_10 > dsr_100, "Más trials → mayor penalización → menor DSR"


# =========================================================================== #
# 7. _compute_period_metrics — solo dir_acc y AUC (sin proxy económico)        #
# =========================================================================== #


class TestComputePeriodMetrics:
    """Tests de _compute_period_metrics tras eliminar el proxy económico."""

    def _make_oos_data(self, n: int = 300, seed: int = 0) -> tuple:
        """Genera datos OOS sintéticos para regresión."""
        rng = np.random.default_rng(seed)
        dates = pd.date_range("2009-03-10", periods=n, freq="B").to_numpy()
        y_true = rng.normal(0.0004, 0.012, n)
        y_pred = y_true + rng.normal(0, 0.005, n)
        return dates, y_true, y_pred

    def test_period_metrics_has_core_keys(self):
        """Cada entrada incluye las claves de dir_acc, auc_roc, mae."""
        from data_pipeline.ml.training import _compute_period_metrics

        dates, y_true, y_pred = self._make_oos_data(n=300)
        results = _compute_period_metrics(
            oos_dates=dates,
            y_true=y_true,
            y_pred=y_pred,
            task_type="regression",
        )
        assert len(results) > 0
        for r in results:
            assert "directional_accuracy" in r
            assert "auc_roc" in r
            assert "mae" in r
            assert "n_predictions" in r

    def test_economic_keys_absent(self):
        """Las claves económicas (sharpe/sortino/mdd/down_capture) no están en el dict."""
        from data_pipeline.ml.training import _compute_period_metrics

        dates, y_true, y_pred = self._make_oos_data(n=300)
        results = _compute_period_metrics(
            oos_dates=dates,
            y_true=y_true,
            y_pred=y_pred,
            task_type="regression",
        )
        for r in results:
            assert "sharpe" not in r
            assert "sortino" not in r
            assert "mdd" not in r
            assert "down_capture" not in r

    def test_dir_acc_in_unit_interval(self):
        """directional_accuracy siempre en [0, 1]."""
        from data_pipeline.ml.training import _compute_period_metrics

        dates, y_true, y_pred = self._make_oos_data(n=200)
        results = _compute_period_metrics(
            oos_dates=dates,
            y_true=y_true,
            y_pred=y_pred,
            task_type="regression",
        )
        for r in results:
            da = r["directional_accuracy"]
            assert 0.0 <= da <= 1.0, f"dir_acc fuera de [0,1]: {da}"

    def test_classification_auc_present_with_proba(self):
        """Para clasificación con y_proba, auc_roc se calcula donde aplica."""
        from data_pipeline.ml.training import _compute_period_metrics

        rng = np.random.default_rng(7)
        n = 300
        dates  = pd.date_range("2009-03-10", periods=n, freq="B").to_numpy()
        y_true = rng.choice([0, 1], n).astype(float)
        y_pred = rng.choice([0, 1], n).astype(float)
        y_proba = rng.uniform(0, 1, n)

        results = _compute_period_metrics(
            oos_dates=dates,
            y_true=y_true,
            y_pred=y_pred,
            task_type="classification",
            y_proba=y_proba,
        )
        has_auc = any(r.get("auc_roc") is not None for r in results)
        assert has_auc, "Con y_proba y clasificación, algún período debe tener AUC"


# =========================================================================== #
# 7b. compute_regime_metrics — métricas económicas reales por régimen           #
# =========================================================================== #


class TestComputeRegimeMetrics:
    """Tests de compute_regime_metrics en backtest/regime_metrics.py."""

    def _make_backtest_result(self, n: int = 600, seed: int = 0,
                              with_benchmark: bool = True):
        """Genera un BacktestResult sintético usando run_backtest."""
        from data_pipeline.backtest.backtest_engine import run_backtest
        from data_pipeline.backtest.strategies import BuyAndHoldStrategy
        from data_pipeline.backtest.transaction_costs import DEFAULT_COST_MODEL

        rng = np.random.default_rng(seed)
        dates  = pd.bdate_range("2009-03-10", periods=n)
        prices = pd.Series(
            100.0 * np.exp(np.cumsum(rng.normal(0.0004, 0.012, n))),
            index=dates,
            name="SPY",
        )
        bm_prices = prices if with_benchmark else None
        return run_backtest(
            prices,
            BuyAndHoldStrategy(),
            initial_capital=10_000.0,
            cost_model=DEFAULT_COST_MODEL,
            benchmark_prices=bm_prices,
        )

    def test_returns_list_of_dicts(self):
        """compute_regime_metrics devuelve una lista de dicts."""
        from data_pipeline.backtest.regime_metrics import compute_regime_metrics

        result = self._make_backtest_result()
        rows = compute_regime_metrics(result)
        assert isinstance(rows, list)
        assert len(rows) > 0
        for row in rows:
            assert isinstance(row, dict)

    def test_required_keys_present(self):
        """Cada fila incluye las claves obligatorias."""
        from data_pipeline.backtest.regime_metrics import compute_regime_metrics

        result = self._make_backtest_result()
        rows = compute_regime_metrics(result)
        required = {"regime", "period_start", "period_end", "n_obs",
                    "sharpe", "sortino", "max_drawdown_pct", "calmar", "down_capture"}
        for row in rows:
            assert required.issubset(row.keys()), (
                f"Claves ausentes en régimen '{row.get('regime')}': "
                f"{required - row.keys()}"
            )

    def test_long_bull_has_full_metrics(self):
        """El régimen long_bull tiene >= 30 obs → métricas no None."""
        from data_pipeline.backtest.regime_metrics import compute_regime_metrics

        result = self._make_backtest_result(n=600)
        rows = compute_regime_metrics(result)
        lb = next((r for r in rows if r["regime"] == "long_bull"), None)
        assert lb is not None, "Régimen 'long_bull' no encontrado"
        assert lb["n_obs"] >= 30
        assert lb["sharpe"] is not None
        assert lb["sortino"] is not None
        assert lb["max_drawdown_pct"] is not None
        assert lb["calmar"] is not None

    def test_small_regime_metrics_are_none(self):
        """Régimen con n_obs < MIN_OBS tiene métricas como None."""
        from data_pipeline.backtest.regime_metrics import MIN_OBS, compute_regime_metrics
        from data_pipeline.backtest.backtest_engine import run_backtest
        from data_pipeline.backtest.strategies import BuyAndHoldStrategy
        from data_pipeline.backtest.transaction_costs import DEFAULT_COST_MODEL

        rng = np.random.default_rng(42)
        dates  = pd.bdate_range("2020-02-03", periods=150)
        prices = pd.Series(
            100.0 * np.exp(np.cumsum(rng.normal(-0.003, 0.03, 150))),
            index=dates, name="SPY",
        )
        result = run_backtest(prices, BuyAndHoldStrategy(), cost_model=DEFAULT_COST_MODEL)
        rows = compute_regime_metrics(result)

        crash = next((r for r in rows if r["regime"] == "covid_crash"), None)
        if crash is not None and crash["n_obs"] < MIN_OBS:
            assert crash["sharpe"] is None
            assert crash["sortino"] is None
            assert crash["max_drawdown_pct"] is None

    def test_mdd_in_percent_range(self):
        """max_drawdown_pct en [0, 100] cuando no es None."""
        from data_pipeline.backtest.regime_metrics import compute_regime_metrics

        result = self._make_backtest_result(n=600)
        rows = compute_regime_metrics(result)
        for row in rows:
            mdd = row["max_drawdown_pct"]
            if mdd is not None:
                assert 0.0 <= mdd <= 100.0, f"MDD fuera de [0,100]%: {mdd}"

    def test_down_capture_with_benchmark(self):
        """Con benchmark BuyAndHold == precios → down_capture no es None."""
        from data_pipeline.backtest.regime_metrics import compute_regime_metrics

        result = self._make_backtest_result(n=600, with_benchmark=True)
        rows = compute_regime_metrics(result)
        lb = next((r for r in rows if r["regime"] == "long_bull"), None)
        if lb is not None and lb["n_obs"] >= 30:
            assert lb["down_capture"] is not None

    def test_no_benchmark_down_capture_none(self):
        """Sin benchmark, down_capture siempre es None."""
        from data_pipeline.backtest.regime_metrics import compute_regime_metrics

        result = self._make_backtest_result(n=600, with_benchmark=False)
        rows = compute_regime_metrics(result)
        for row in rows:
            assert row["down_capture"] is None

    def test_empty_steps_returns_empty(self):
        """BacktestResult sin steps → lista vacía."""
        from data_pipeline.backtest.regime_metrics import compute_regime_metrics

        class _FakeResult:
            steps = []
            benchmark_equity = None

        rows = compute_regime_metrics(_FakeResult())
        assert rows == []


# =========================================================================== #
# 8. Integración: sortino en compute_all_metrics no rompe existing calls        #
# =========================================================================== #


@pytest.mark.slow
class TestBackwardCompatibility:
    """Verifica que los cambios no rompen código existente."""

    def test_compute_all_metrics_still_returns_all_classic_keys(self):
        """Los campos originales de compute_all_metrics siguen presentes."""
        rng = np.random.default_rng(42)
        returns = pd.Series(rng.normal(0.0003, 0.01, 252))
        equity  = _equity_from_returns(returns.values)
        metrics = compute_all_metrics(equity_curve=equity, daily_returns=returns)

        classic_keys = [
            "total_return_pct", "annualized_return_pct", "sharpe_ratio",
            "max_drawdown_pct", "calmar_ratio", "final_equity_eur", "profit_eur",
        ]
        for key in classic_keys:
            assert key in metrics, f"Clave clásica '{key}' ausente"

    def test_evaluate_model_regression_unchanged(self):
        """evaluate_model regresión devuelve el mismo conjunto de claves que antes."""
        from data_pipeline.ml.ml_contract import evaluate_model

        class _MockReg:
            def predict(self, X):
                return np.random.default_rng(0).normal(0, 0.01, len(X))

        rng = np.random.default_rng(0)
        n = 40
        X = pd.DataFrame(rng.normal(0, 1, (n, 2)))
        y = pd.Series(rng.normal(0, 0.01, n))
        m = evaluate_model(_MockReg(), X, y, task_type="regression")

        assert "mae" in m
        assert "rmse" in m
        assert "r2" in m
        assert "directional_accuracy" in m
        # recall_bearish no debe aparecer en regresión
        assert "recall_bearish" not in m


# =========================================================================== #
# 9. Integración BacktestEngine: excess_return_net_pct con benchmark + IRPF    #
# =========================================================================== #


@pytest.mark.slow
class TestExcessReturnNetPctIntegration:
    """Verifica que excess_return_net_pct aparece en BacktestResult.metrics."""

    def test_excess_return_net_pct_in_backtest_result_with_benchmark(self):
        """Con benchmark + TaxRegime IRPF, excess_return_net_pct debe aparecer."""
        from data_pipeline.backtest.backtest_engine import run_backtest
        from data_pipeline.backtest.strategies import BuyAndHoldStrategy
        from data_pipeline.backtest.tax import TaxRegime

        rng = np.random.default_rng(7)
        dates = pd.bdate_range("2020-01-02", periods=300)
        log_rets = rng.normal(0.0004, 0.012, 300)
        prices = pd.Series(
            100.0 * np.exp(np.cumsum(log_rets)), index=dates, name="SPY"
        )
        result = run_backtest(
            prices,
            BuyAndHoldStrategy(),
            initial_capital=10_000.0,
            benchmark_prices=prices,
            tax_regime=TaxRegime.IRPF_INDIVIDUAL,
        )
        assert "excess_return_net_pct" in result.metrics
        assert isinstance(result.metrics["excess_return_net_pct"], float)

    def test_excess_return_net_pct_absent_without_benchmark(self):
        """Sin benchmark, excess_return_net_pct no debe aparecer."""
        from data_pipeline.backtest.backtest_engine import run_backtest
        from data_pipeline.backtest.strategies import BuyAndHoldStrategy
        from data_pipeline.backtest.tax import TaxRegime

        rng = np.random.default_rng(8)
        dates = pd.bdate_range("2020-01-02", periods=200)
        prices = pd.Series(
            100.0 * np.exp(np.cumsum(rng.normal(0.0003, 0.01, 200))),
            index=dates, name="SPY",
        )
        result = run_backtest(
            prices,
            BuyAndHoldStrategy(),
            initial_capital=10_000.0,
            tax_regime=TaxRegime.IRPF_INDIVIDUAL,
        )
        assert "excess_return_net_pct" not in result.metrics
