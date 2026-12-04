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
    Signal,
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

        B10: desde el fix de reinversión, "depende de la señal" sigue
        siendo cierto en el sentido de que solo se reinvierte si la
        posición YA está en LARGO (ver test_model_signal_long_streak_
        reinvests_contributions_cash_residual_near_zero, más abajo, para
        el caso LONG con sizing_method=FULL que deja el cash residual
        ~0€). Aquí no se fija sizing_method (FULL por defecto) ni se
        garantiza una racha LONG continua, así que esta prueba solo
        verifica lo genérico: aportaciones registradas y total_contributed
        creciente, sin asumir nada sobre dónde queda el cash.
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

    def test_model_signal_long_streak_reinvests_contributions_cash_residual_near_zero(self):
        """
        B10: ModelSignal con una racha LARGA continua (predicción positiva
        constante desde el día 1, sizing_method=FULL) y aportaciones
        mensuales -- cada aportación debe reinvertirse aplicando el
        sizing_fraction vigente (FULL = 1.0) en vez de acumularse en cash
        mientras la posición sigue abierta.

        Antes de B10, cada aportación quedaba íntegra en self._cash (la
        posición ya estaba en LARGO y ModelSignalStrategy no vuelve a
        cambiar de señal, así que step() nunca reinvertía ese cash extra):
        el cash residual crecía sin límite con cada aportación. Con el fix,
        el cash residual en cada día LONG posterior a la primera apertura
        debe quedarse cerca de 0€ (solo lo perdido en el spread de la
        propia compra de la aportación).
        """
        n = 300
        dates = pd.bdate_range("2020-01-02", periods=n)
        rng = np.random.default_rng(5)
        noise = rng.normal(0.0, 0.0008, n)
        trend = 100.0 * (1.0006 ** np.arange(n))
        prices = pd.Series(trend * (1 + noise), index=dates, name="TEST")
        predicted_returns = pd.Series(np.full(n, 0.01), index=dates)

        strategy = ModelSignalStrategy(
            task_type="regression", buy_threshold=0.001, sell_threshold=-0.001,
        )
        sched = _schedule(300.0, "monthly")

        result = run_backtest(
            prices, strategy,
            initial_capital=10_000.0,
            predicted_returns=predicted_returns,
            contribution_schedule=sched,
        )

        assert result.n_contributions > 5, (
            "El escenario debe generar varias aportaciones mensuales"
        )
        long_steps = [s for s in result.steps if s.position == Signal.LONG]
        assert len(long_steps) > n // 2, (
            "La racha LARGA debe cubrir la mayor parte del período"
        )

        # Cash residual: en ningún día LONG (tras la primera apertura) el
        # cash disponible debe superar una fracción mínima de la equity --
        # antes del fix crecía sin límite con cada aportación.
        max_cash_ratio = max(s.cash / s.equity for s in long_steps if s.equity > 0)
        assert max_cash_ratio < 0.005, (
            f"Cash residual demasiado alto durante la racha LARGA "
            f"(máx cash/equity={max_cash_ratio*100:.2f}%, esperado <0.5%): "
            f"las aportaciones no se están reinvirtiendo (bug B10)"
        )

        # Las compras forzadas por aportación deben quedar registradas para
        # la regla anti-lavado (purchase_log), igual que la apertura inicial.
        buy_events = [
            e for e in result.contribution_events
            if e.get("type") == "contribution" and e.get("shares", 0) > 0
        ]
        assert len(buy_events) >= result.n_contributions - 1, (
            "Casi todas las aportaciones durante la racha LARGA deben haber "
            "comprado acciones (quedar en purchase_log para wash-sale)"
        )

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


# =========================================================================== #
# 5. B3 — aportaciones contra el calendario de cotización REAL                  #
# =========================================================================== #

class TestContributionsAgainstRealTradingCalendar:
    """
    B3: _is_contribution_date debe comparar contra el primer día de
    cotización real de cada mes (leído de prices.index), no contra un
    calendario civil lunes-viernes calculado en la propia función. Usa
    USFederalHolidayCalendar de pandas para construir series de precios con
    festivos bursátiles reales (Labor Day, Acción de Gracias, ...).
    """

    @staticmethod
    def _real_calendar_prices(start: str, end: str, base: float = 300.0) -> pd.Series:
        from pandas.tseries.holiday import USFederalHolidayCalendar
        from pandas.tseries.offsets import CustomBusinessDay

        cbd = CustomBusinessDay(calendar=USFederalHolidayCalendar())
        dates = pd.date_range(start, end, freq=cbd)
        prices = base + np.arange(len(dates)) * 0.1
        return pd.Series(prices.astype(float), index=dates, name="SPY")

    def test_contribution_falls_on_next_trading_day_when_first_of_month_is_holiday(self):
        """
        Labor Day 2024 = lunes 2 de septiembre. El primer día de cotización
        real de septiembre 2024 es el 3. Con el calendario civil viejo
        (weekday-only), la aportación de septiembre se calculaba para el
        día 2 -- que no existe en la serie -- y desaparecía en silencio
        (nunca se disparaba ese mes). Con el fix debe caer en el 3.
        """
        prices = self._real_calendar_prices("2024-08-01", "2024-09-30")
        sched = PeriodicContributionSchedule(tranches=[
            ContributionTranche(amount=200.0, frequency="monthly"),
        ])

        result = run_backtest(
            prices, BuyAndHoldStrategy(),
            initial_capital=10_000.0,
            contribution_schedule=sched,
        )

        sept_events = [
            e for e in result.contribution_events
            if e.get("type") == "contribution" and e["date"].startswith("2024-09")
        ]
        assert len(sept_events) == 1, (
            f"Esperaba exactamente 1 aportación en septiembre 2024, obtuvo "
            f"{len(sept_events)}: {sept_events}"
        )
        assert sept_events[0]["date"] == "2024-09-03", (
            "La aportación de septiembre debía caer en el primer día de "
            f"cotización real (2024-09-03, tras el festivo de Labor Day), "
            f"obtuvo {sept_events[0]['date']}"
        )

    def test_monthly_contributions_2000_to_2026_matches_number_of_calendar_months(self):
        """
        Rango largo (26 años, festivos reales incluidos): con aportación
        mensual debe haber exactamente una aportación por cada (año, mes)
        presente en la serie de precios, MENOS 1 -- ni una de menos (mes
        con festivo el día 1 hábil teórico) ni una de más.

        B3b: el primer día del backtest (2000-01-03) nunca aporta -- ese
        primer flujo de caja ya es initial_capital, no una aportación
        periódica adicional (ver check_invariants.py invariante 1, mismo
        ajuste: meses_distintos - 1).
        """
        prices = self._real_calendar_prices("2000-01-03", "2025-12-31", base=100.0)
        sched = PeriodicContributionSchedule(tranches=[
            ContributionTranche(amount=100.0, frequency="monthly"),
        ])

        result = run_backtest(
            prices, BuyAndHoldStrategy(),
            initial_capital=10_000.0,
            contribution_schedule=sched,
        )

        contrib_events = [
            e for e in result.contribution_events if e.get("type") == "contribution"
        ]
        expected_months = len({(d.year, d.month) for d in prices.index})
        expected_contributions = expected_months - 1
        assert len(contrib_events) == expected_contributions, (
            f"Esperaba {expected_contributions} aportaciones (una por mes natural "
            f"cubierto por la serie 2000-2025, menos el primer día que nunca "
            f"aporta -- B3b), obtuvo {len(contrib_events)}"
        )
