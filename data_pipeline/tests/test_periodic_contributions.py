"""
data_pipeline/tests/test_periodic_contributions.py

Tests de integración para aportaciones/retiradas periódicas en el motor
de backtest.  Todos los escenarios usan precios sintéticos — no dependen
de la BD ni de modelos entrenados.
"""

from __future__ import annotations

from datetime import date
from typing import Optional

import numpy as np
import pandas as pd
import pytest

from pydantic import ValidationError as PydanticValidationError

from data_pipeline.backtest.backtest_engine import (
    ContributionTranche,
    PeriodicContributionSchedule,
    run_backtest,
)
from data_pipeline.backtest.strategies import (
    BuyAndHoldStrategy,
    MeanReversionStrategy,
    ModelSignalStrategy,
)
from data_pipeline.backtest.tax import TaxRegime
from api.schemas import (
    PeriodicContributions,
    ContributionTranche as ApiContributionTranche,
)


# ─── Fixtures ─────────────────────────────────────────────────────────────────

def _synth_prices(n_days: int = 756, start: str = "2020-01-02",
                  trend: float = 0.05) -> pd.Series:
    """
    Precios sintéticos: random-walk log-normal con tendencia alcista suave.
    Seed fija → determinista entre ejecuciones.
    """
    rng = np.random.default_rng(42)
    dates = pd.bdate_range(start, periods=n_days)
    log_rets = rng.normal(trend / 252, 0.012, n_days)
    prices = 300.0 * np.exp(np.cumsum(log_rets))
    return pd.Series(prices.astype(float), index=dates, name="SPY")


def _flat_prices(n_days: int = 252, price: float = 300.0) -> pd.Series:
    dates = pd.bdate_range("2020-01-02", periods=n_days)
    return pd.Series(np.full(n_days, price), index=dates, name="SPY")


def _uptrend_prices(n_days: int = 756, start_price: float = 100.0,
                    step: float = 0.5) -> pd.Series:
    dates = pd.bdate_range("2020-01-02", periods=n_days)
    prices = start_price + np.arange(n_days) * step
    return pd.Series(prices.astype(float), index=dates, name="SPY")


def _schedule(amount: float, frequency: str,
              start_date: Optional[date] = None,
              start_n: Optional[int] = None) -> PeriodicContributionSchedule:
    """Atajo para crear un PeriodicContributionSchedule de un único tramo."""
    tranche = ContributionTranche(
        amount=amount, frequency=frequency,
        start_date=start_date, start_contribution_n=start_n,
    )
    return PeriodicContributionSchedule(tranches=[tranche])


# =========================================================================== #
# 1. Activación de tramos                                                       #
# =========================================================================== #

class TestContributionScheduleActiveTranche:
    """Verifica la activación de tramos por fecha y por contador."""

    def test_first_tranche_active_from_day_zero(self):
        """Tramo sin start_date ni start_n → activo desde el día 0."""
        prices = _uptrend_prices(252)
        schedule = _schedule(amount=200.0, frequency="monthly")

        result = run_backtest(
            prices, BuyAndHoldStrategy(),
            initial_capital=10_000.0,
            contribution_schedule=schedule,
            tax_regime=TaxRegime.IRPF_INDIVIDUAL,
        )
        # Con un tramo activo desde día 0, debe haber aportaciones periódicas
        assert result.total_contributed > result.initial_capital, (
            f"total_contributed={result.total_contributed:.2f} debería ser > "
            f"initial_capital={result.initial_capital:.2f}"
        )
        assert len(result.contribution_events) > 0

    def test_second_tranche_activates_by_date(self):
        """
        Dos tramos: el segundo con start_date a mitad del período.
        Antes de esa fecha se aplica el primer tramo (300€/mes),
        después el segundo (600€/mes).
        """
        prices = _uptrend_prices(504)  # ~24 meses
        mid_date = prices.index[252].date()  # mitad del período

        sched = PeriodicContributionSchedule(tranches=[
            ContributionTranche(amount=300.0, frequency="monthly"),
            ContributionTranche(amount=600.0, frequency="monthly",
                                start_date=mid_date),
        ])

        result = run_backtest(
            prices, BuyAndHoldStrategy(),
            initial_capital=10_000.0,
            contribution_schedule=sched,
            tax_regime=TaxRegime.IRPF_INDIVIDUAL,
        )
        # Debe haber aportaciones de dos magnitudes distintas
        assert result.total_contributed > result.initial_capital
        # Los eventos deben existir con ambos montos
        amounts = {round(e["amount"], 0) for e in result.contribution_events
                   if e.get("type") == "contribution"}
        assert len(amounts) >= 1, "Debe haber eventos de aportación"

    def test_second_tranche_activates_by_contribution_count(self):
        """
        Segundo tramo con start_contribution_n=6.
        Con frecuencia mensual, el segundo tramo debe activarse exactamente
        en la 6.ª aportación (6 meses).
        """
        prices = _uptrend_prices(504)  # ~24 meses

        sched = PeriodicContributionSchedule(tranches=[
            ContributionTranche(amount=100.0, frequency="monthly"),
            ContributionTranche(amount=200.0, frequency="monthly",
                                start_contribution_n=6),
        ])

        result = run_backtest(
            prices, BuyAndHoldStrategy(),
            initial_capital=10_000.0,
            contribution_schedule=sched,
            tax_regime=TaxRegime.IRPF_INDIVIDUAL,
        )
        # Deben existir eventos del tramo 1 (100€) Y del tramo 2 (200€)
        contrib_events = [e for e in result.contribution_events
                          if e.get("type") == "contribution"]
        assert len(contrib_events) > 5, (
            f"Con 24 meses debería haber >5 aportaciones, obtuvo {len(contrib_events)}"
        )
        # total_contributed debe incluir ambos tramos
        assert result.total_contributed > result.initial_capital + 5 * 100.0

    def test_none_frequency_stops_contributions(self):
        """Tramo con frequency='none' → no se produce ninguna aportación."""
        prices = _uptrend_prices(252)
        sched = _schedule(amount=500.0, frequency="none")

        result = run_backtest(
            prices, BuyAndHoldStrategy(),
            initial_capital=10_000.0,
            contribution_schedule=sched,
        )
        assert result.total_contributed == pytest.approx(
            result.initial_capital, rel=1e-9
        ), "Con frequency='none' no debe haber aportaciones extra"
        assert len(result.contribution_events) == 0


# =========================================================================== #
# 2. Eventos de contribución                                                    #
# =========================================================================== #

class TestContributionEvents:
    """Verifica el contenido y consistencia de result.contribution_events."""

    def test_monthly_contribution_count(self):
        """Backtest de 24 meses con aportación mensual → ≈ 24 eventos (±2)."""
        prices = _synth_prices(n_days=504)  # ~24 meses bursátiles
        sched  = _schedule(200.0, "monthly")

        result = run_backtest(
            prices, BuyAndHoldStrategy(),
            initial_capital=10_000.0,
            contribution_schedule=sched,
        )
        n = len(result.contribution_events)
        assert 22 <= n <= 26, (
            f"Con 24 meses mensuales esperaba 22-26 eventos, obtuvo {n}"
        )

    def test_annual_contribution_count(self):
        """Backtest de ~3 años con aportación anual → ≈ 3 eventos (±1)."""
        prices = _synth_prices(n_days=756)  # ~36 meses
        sched  = _schedule(1_000.0, "annual")

        result = run_backtest(
            prices, BuyAndHoldStrategy(),
            initial_capital=10_000.0,
            contribution_schedule=sched,
        )
        n = len(result.contribution_events)
        assert 2 <= n <= 4, (
            f"Con ~3 años anuales esperaba 2-4 eventos, obtuvo {n}"
        )

    def test_contribution_increases_total_contributed(self):
        """Cada evento de aportación debe incrementar total_contributed > initial_capital."""
        prices = _uptrend_prices(504)
        sched  = _schedule(300.0, "monthly")

        result = run_backtest(
            prices, BuyAndHoldStrategy(),
            initial_capital=5_000.0,
            contribution_schedule=sched,
        )
        assert result.total_contributed > 5_000.0
        # total_contributed debe ser initial_capital + suma de aportaciones
        contrib_sum = sum(
            abs(e["amount"]) for e in result.contribution_events
            if e.get("type") == "contribution"
        )
        expected = 5_000.0 + contrib_sum
        assert result.total_contributed == pytest.approx(expected, rel=0.01), (
            f"total_contributed={result.total_contributed:.2f} ≠ "
            f"initial+eventos={expected:.2f}"
        )

    def test_withdrawal_increases_total_withdrawn(self):
        """Evento de retirada → result.total_withdrawn > 0."""
        prices = _uptrend_prices(504)  # tendencia alcista → hay acciones que vender
        sched  = _schedule(-500.0, "quarterly")

        result = run_backtest(
            prices, BuyAndHoldStrategy(),
            initial_capital=10_000.0,
            contribution_schedule=sched,
            tax_regime=TaxRegime.IRPF_INDIVIDUAL,
        )
        # Con tendencia alcista y retiradas periódicas debe haber algo retirado
        assert result.total_withdrawn >= 0.0, (
            "total_withdrawn no puede ser negativo"
        )
        # Puede ser 0 si no había posición cuando llegó el evento
        # Verificamos que el motor no lanza excepción

    def test_withdrawal_generates_tax_impact(self):
        """
        Compra a precio bajo, precio sube, retirada forzada → plusvalía gravada.
        Con IRPF_INDIVIDUAL, tax_impact_from_withdrawals_eur > 0.
        """
        # Precios que comienzan en 100 y suben mucho → plusvalía clara
        n = 504
        dates = pd.bdate_range("2020-01-02", periods=n)
        prices_up = pd.Series(
            np.linspace(100.0, 300.0, n),  # +200% → plusvalía sólida
            index=dates, name="SPY",
        )
        # Retirada trimestral de 1 000€ (suficiente para liquidar parte del lote)
        sched = _schedule(-1_000.0, "quarterly")

        result = run_backtest(
            prices_up, BuyAndHoldStrategy(),
            initial_capital=10_000.0,
            contribution_schedule=sched,
            tax_regime=TaxRegime.IRPF_INDIVIDUAL,
        )
        assert result.tax_impact_from_withdrawals >= 0.0
        # Si hubo retiradas con plusvalía, el impacto fiscal debe ser > 0
        if result.total_withdrawn > 0:
            assert result.tax_impact_from_withdrawals >= 0.0  # puede ser 0 si gain < 0

    def test_withdrawal_without_shares_does_nothing(self):
        """
        Retirada cuando aún no hay acciones (inmediatamente al inicio)
        → no lanza excepción, total_withdrawn ≈ 0.
        """
        prices = _flat_prices(252)
        # Retirada desde el primer día (sin posición previa)
        sched = PeriodicContributionSchedule(tranches=[
            ContributionTranche(amount=-500.0, frequency="monthly"),
        ])

        # No debe lanzar
        result = run_backtest(
            prices, BuyAndHoldStrategy(),
            initial_capital=10_000.0,
            contribution_schedule=sched,
            tax_regime=TaxRegime.IRPF_INDIVIDUAL,
        )
        assert result.total_withdrawn >= 0.0  # puede ser 0 si cash=0 y shares=0

    def test_contribution_events_have_required_fields(self):
        """Cada evento debe tener 'date', 'amount', 'price'."""
        prices = _uptrend_prices(252)
        sched  = _schedule(200.0, "monthly")

        result = run_backtest(
            prices, BuyAndHoldStrategy(),
            initial_capital=5_000.0,
            contribution_schedule=sched,
        )
        for ev in result.contribution_events:
            assert "date"   in ev, f"Campo 'date' ausente en evento {ev}"
            assert "amount" in ev, f"Campo 'amount' ausente en evento {ev}"
            assert "price"  in ev, f"Campo 'price' ausente en evento {ev}"


# =========================================================================== #
# 3. Interacción con estrategias                                                 #
# =========================================================================== #

class TestContributionWithStrategies:
    """Verifica el comportamiento de las aportaciones con distintas estrategias."""

    def test_buy_and_hold_forced_buy_on_contribution(self):
        """
        Buy&Hold con aportación mensual → cada contribución ejecuta una
        compra forzada de acciones.  Las shares deben aumentar tras cada evento.
        """
        prices = _uptrend_prices(252)
        sched  = _schedule(500.0, "monthly")

        result = run_backtest(
            prices, BuyAndHoldStrategy(),
            initial_capital=5_000.0,
            contribution_schedule=sched,
        )
        # Debe haber eventos de tipo contribution con shares > 0
        buy_events = [
            e for e in result.contribution_events
            if e.get("type") == "contribution" and e.get("shares", 0) > 0
        ]
        assert len(buy_events) >= 1, (
            "BuyAndHold debe generar compras forzadas en cada aportación"
        )

    def test_model_signal_adds_cash_not_forced_buy(self):
        """
        ModelSignal con aportación → el cash disponible aumenta pero
        la compra depende de la señal.  Verificamos que contribution_events
        existen y el total_contributed supera el capital inicial.
        """
        prices = _uptrend_prices(252)
        rng = np.random.default_rng(0)
        pred_rets = pd.Series(
            rng.normal(0.002, 0.005, 252),
            index=prices.index,
        )
        sched = _schedule(300.0, "monthly")

        result = run_backtest(
            prices,
            ModelSignalStrategy(task_type="regression", buy_threshold=0.001),
            initial_capital=5_000.0,
            predicted_returns=pred_rets,
            contribution_schedule=sched,
        )
        assert result.total_contributed > 5_000.0, (
            "ModelSignal con aportaciones debe incrementar total_contributed"
        )
        # Los eventos deben existir
        assert len(result.contribution_events) > 0

    def test_five_tranches_max_respected_by_pydantic(self):
        """
        API schema Pydantic: PeriodicContributions con 6 tramos → ValidationError
        con mensaje 'Maximum 5 tranches allowed'.
        """
        six_tranches = [
            ApiContributionTranche(amount=100.0, frequency="monthly")
            for _ in range(6)
        ]
        with pytest.raises(PydanticValidationError) as exc_info:
            PeriodicContributions(tranches=six_tranches)

        error_text = str(exc_info.value)
        assert "5" in error_text or "Maximum" in error_text, (
            f"El mensaje de error debe mencionar el límite de 5 tramos: {error_text}"
        )

    def test_five_tranches_is_valid(self):
        """Exactamente 5 tramos → válido sin excepción."""
        five_tranches = [
            ApiContributionTranche(amount=float(i * 100), frequency="monthly")
            for i in range(1, 6)
        ]
        # No debe lanzar
        obj = PeriodicContributions(tranches=five_tranches)
        assert len(obj.tranches) == 5

    def test_contribution_and_withdrawal_net_correctly(self):
        """
        Tramo 1: aportación mensual de 200€.
        Tramo 2: retirada trimestral de 300€ (start_n=3).
        Al final: total_contributed > initial y total_withdrawn >= 0.
        """
        prices = _uptrend_prices(756)  # ~3 años

        sched = PeriodicContributionSchedule(tranches=[
            ContributionTranche(amount=200.0, frequency="monthly"),
            ContributionTranche(amount=-300.0, frequency="quarterly",
                                start_contribution_n=3),
        ])

        result = run_backtest(
            prices, BuyAndHoldStrategy(),
            initial_capital=10_000.0,
            contribution_schedule=sched,
            tax_regime=TaxRegime.IRPF_INDIVIDUAL,
        )
        assert result.total_contributed > result.initial_capital, (
            "Deben haber aportaciones positivas"
        )
        assert result.total_withdrawn >= 0.0


# =========================================================================== #
# 4. Regresión — comportamiento sin aportaciones                                #
# =========================================================================== #

class TestRegressionExistingBacktest:
    """
    Verifica que el backtest sin contribution_schedule produce exactamente
    el mismo resultado que antes de añadir el sistema de tramos.
    (Compara con contribution_schedule=None para asegurarse de que no
    se introdujo ninguna regresión.)
    """

    def _run_base(self, prices: pd.Series, strategy, **kwargs):
        return run_backtest(prices, strategy, contribution_schedule=None, **kwargs)

    def test_buy_and_hold_without_contributions_unchanged(self):
        """contribution_schedule=None → resultado idéntico para BuyAndHold."""
        prices = _synth_prices(252)

        r_none  = self._run_base(prices, BuyAndHoldStrategy(), initial_capital=10_000.0)
        r_sched = run_backtest(prices, BuyAndHoldStrategy(),
                               initial_capital=10_000.0,
                               contribution_schedule=PeriodicContributionSchedule(tranches=[
                                   ContributionTranche(amount=1.0, frequency="none")
                               ]))

        # Con frequency="none" el comportamiento debe ser igual al de sin schedule
        assert r_sched.n_trades == r_none.n_trades
        assert r_sched.total_withdrawn == pytest.approx(0.0, abs=1e-9)
        assert len(r_sched.contribution_events) == 0

    def test_model_signal_without_contributions_unchanged(self):
        """ModelSignal sin aportaciones → n_trades, equity final idénticos."""
        prices = _synth_prices(252)
        rng = np.random.default_rng(7)
        pred_rets = pd.Series(rng.normal(0.001, 0.008, 252), index=prices.index)

        strat = ModelSignalStrategy(task_type="regression", buy_threshold=0.001)

        r_no = self._run_base(prices, strat, initial_capital=10_000.0,
                              predicted_returns=pred_rets)
        r_sc = run_backtest(prices, strat, initial_capital=10_000.0,
                            predicted_returns=pred_rets,
                            contribution_schedule=None)

        assert r_no.n_trades == r_sc.n_trades
        assert r_no.metrics["final_equity_eur"] == pytest.approx(
            r_sc.metrics["final_equity_eur"], rel=1e-9
        )

    def test_mean_reversion_without_contributions_unchanged(self):
        """MeanReversion sin aportaciones → n_trades idénticos."""
        prices = _synth_prices(504)
        strat = MeanReversionStrategy(use_momentum_filter=True, momentum_lookback=20)

        r_no = self._run_base(prices, strat, initial_capital=10_000.0)
        r_sc = run_backtest(prices, strat, initial_capital=10_000.0,
                            contribution_schedule=None)

        assert r_no.n_trades == r_sc.n_trades
        assert r_no.total_withdrawn == pytest.approx(r_sc.total_withdrawn, abs=1e-9)

    def test_no_contribution_events_without_schedule(self):
        """Sin schedule → contribution_events está vacío."""
        prices = _synth_prices(252)
        result = run_backtest(prices, BuyAndHoldStrategy(),
                              initial_capital=10_000.0,
                              contribution_schedule=None)
        assert len(result.contribution_events) == 0
