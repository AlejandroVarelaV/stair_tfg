"""
data_pipeline/backtest/backtest_engine.py

Motor de backtest para la Plataforma de Análisis Financiero.

Modos de operación:
  - Lote (batch):         run_backtest() — ejecuta el período completo de una vez.
  - Paso a paso (step):   BacktestEngine.step() — avanza un día cada llamada.

Estrategias soportadas:
  1. BuyAndHoldStrategy     — baseline
  2. MeanReversionStrategy  — momentum inverso / mean reversion / filtro modelo (combinables)
  3. ModelSignalStrategy     — señal del modelo con umbral de confianza

Características:
  - Position sizing: Full / Fraction / Kelly (completo o fraccionado)
  - Costes de transacción: bid-ask spread (~0.01% por operación)
  - Posición corta: configurable (solo efectivo o corto real)
  - IRPF: tramos sobre ganancia neta total + regla anti-lavado fiscal (2 meses)
  - Métricas: Sharpe, Max Drawdown, Calmar Ratio, comparación vs benchmark
  - Horizonte futuro > 63 días → WARNING; > 252 días → ERROR

Restricciones de diseño del proyecto:
  - shift(1) en features garantizado por ml_contract.load_feature_matrix
  - Logging: logging estándar (setup_file_logger cuando está disponible)
  - Type hints obligatorios en todas las funciones públicas
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from datetime import date
from typing import Any, Dict, FrozenSet, Iterator, List, Optional, Tuple, Union, TYPE_CHECKING

import numpy as np
import pandas as pd

from data_pipeline.backtest.metrics import (
    calculate_mwr,
    calculate_twr,
    compute_all_metrics,
)
from data_pipeline.backtest.transaction_costs import (
    DEFAULT_COST_MODEL,
    TransactionCostModel,
)
from data_pipeline.backtest.sizing import (
    SizingMethod,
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
    TaxCalculator,
    TaxRegime,
    WashSaleTracker,
    compute_irpf,
    compute_tax_summary,
)

# Logging
try:
    from data_pipeline.tasks.utils import setup_file_logger  # type: ignore
    logger = setup_file_logger("backtest_engine")
except Exception:
    logging.basicConfig(level=logging.INFO)
    logger = logging.getLogger("backtest_engine")

# ── Constantes ───────────────────────────────────────────────────────────────
TRANSACTION_COST_RATE = 0.0001   # 0.01% bid-ask spread por operación
TRADING_DAYS_PER_YEAR = 252

# B9: umbral de "acciones ~0" al abrir una posición (sizing_fraction=0.0,
# p.ej. Kelly f*<=0, o cash disponible ~0€) -- ver step()::_GHOST_POSITION.
# Por debajo de este número de acciones, la posición no tiene exposición
# económica real y no se marca como abierta.
_GHOST_POSITION_EPSILON_SHARES = 1e-9

# B8: días de cotización que cubre un período de la granularidad del
# modelo -- usado para convertir el retorno predicho (a horizonte h
# períodos) a un retorno diario equivalente antes de calcular Kelly
# continuo (ver step()::_predicted_return_for_kelly). Aproximación lineal
# estándar (return_diario ≈ return_horizonte / días_cubiertos), no
# compuesta -- suficiente para el propósito de Kelly (orden de magnitud
# del sizing, no un pricing exacto).
_DAYS_PER_PERIOD: Dict[str, int] = {
    "daily":   1,
    "weekly":  5,
    "monthly": 21,
}


def _net_sell_price(price: float, transaction_cost_rate: float) -> float:
    """
    Precio neto de venta para base imponible (posiciones LONG): descuenta el
    coste de transacción del precio de mercado, igual que el cash real de la
    venta (close_value - cost == shares * _net_sell_price(price, rate)).

    Única fuente de verdad para este cálculo — usarlo tanto en el cierre
    normal (step()) como en la liquidación forzada (finalize()) evita que
    ambos caminos vuelvan a divergir (motivo del bug corregido: finalize()
    calculaba la base imponible con el precio crudo, sin este descuento).
    """
    return price - price * transaction_cost_rate


# ── Tipos de estrategia ───────────────────────────────────────────────────────
Strategy = Union[BuyAndHoldStrategy, MeanReversionStrategy, ModelSignalStrategy]


# ── Aportaciones periódicas ───────────────────────────────────────────────────

@dataclass
class PeriodicContribution:
    """
    Aportación periódica de capital (legacy, un único tramo).

    Modela el caso de un inversor que añade capital de forma regular.
    La aportación se añade al efectivo disponible el primer día hábil
    del período correspondiente.

    Args:
        amount:     Importe de cada aportación en euros.
        frequency:  'monthly' | 'quarterly'.
        start_date: Fecha de inicio (inclusive). Si None, se usa la
                    primera fecha del backtest.
    """
    amount:     float
    frequency:  str                    # "monthly" | "quarterly"
    start_date: Optional[date] = None


# Meses de contribución para cada frecuencia (None = todos los meses)
_CONTRIBUTION_MONTHS: Dict[str, Optional[FrozenSet[int]]] = {
    "monthly":      None,                    # cualquier mes
    "quarterly":    frozenset({1, 4, 7, 10}),
    "four_monthly": frozenset({1, 5, 9}),    # ene / may / sep
    "biannual":     frozenset({1, 7}),       # ene / jul
    "annual":       frozenset({1}),          # solo enero
    "none":         frozenset(),             # nunca
}


@dataclass
class ContributionTranche:
    """
    Tramo de aportaciones/retiradas periódicas (nuevo sistema multi-tramo).

    Args:
        amount:               Importe en euros. Positivo = aportación,
                              negativo = retirada.
        frequency:            Frecuencia (ver _CONTRIBUTION_MONTHS).
        start_date:           Fecha de inicio del tramo (inclusive).
        start_contribution_n: N.º de aportación (1-based) en que empieza.
    """
    amount:               float
    frequency:            str
    start_date:           Optional[date] = None
    start_contribution_n: Optional[int]  = None  # 1-based


@dataclass
class PeriodicContributionSchedule:
    """Lista de tramos de aportaciones/retiradas periódicas."""
    tranches: List[ContributionTranche]


def _first_trading_day_by_month(index: pd.DatetimeIndex) -> Dict[Tuple[int, int], date]:
    """
    B3: mapea cada (año, mes) presente en `index` al primer día de
    COTIZACIÓN REAL de ese mes, leído de la propia serie de precios --
    nunca del calendario civil (lunes-viernes).

    Antes, _is_contribution_date calculaba el "primer día hábil" contando
    solo fines de semana (y el 1 de enero), sin conocer los festivos
    bursátiles reales (Labor Day, Thanksgiving, Juneteenth, ...). Si ese
    día calculado no existía en `prices.index` (p.ej. el lunes de Labor
    Day), la comparación `current_date == first_bday` nunca se cumplía
    para ningún día del mes -- la aportación de ese mes desaparecía en
    silencio en vez de caer en el siguiente día de cotización real.

    Se calcula una sola vez por backtest (antes del bucle principal en
    run_backtest) a partir de `prices.index`, que es la única fuente de
    verdad sobre qué días cotizó el activo.
    """
    result: Dict[Tuple[int, int], date] = {}
    for ts in index:
        d = ts.date() if hasattr(ts, "date") else date.fromisoformat(str(ts)[:10])
        key = (d.year, d.month)
        if key not in result:
            result[key] = d
    return result


def _is_contribution_date(
    current_date:           date,
    frequency:               str,
    start_date:              date,
    trading_days_by_month:   Dict[Tuple[int, int], date],
) -> bool:
    """
    Devuelve True si current_date es el primer día de cotización REAL del
    período de aportación (ver _first_trading_day_by_month) y es >= start_date.

    Frecuencias soportadas: monthly, quarterly, four_monthly,
    biannual, annual, none.
    """
    if current_date < start_date:
        return False
    months = _CONTRIBUTION_MONTHS.get(frequency, frozenset())
    if months is not None and len(months) == 0:
        return False  # frequency == "none"
    first_trading_day = trading_days_by_month.get((current_date.year, current_date.month))
    if first_trading_day is None or current_date != first_trading_day:
        return False
    if months is None:
        return True   # monthly — todos los meses
    return current_date.month in months


def _get_active_tranche(
    tranches:           List[ContributionTranche],
    current_date:       date,
    contribution_count: int,   # aportaciones ya realizadas (antes de este día)
) -> Optional[ContributionTranche]:
    """
    Devuelve el tramo activo más reciente (el último cuya condición
    de inicio ha sido alcanzada).

    Para tramos con start_date:            activo si current_date >= start_date.
    Para tramos con start_contribution_n:  activo si el próximo evento
                                           sería la N-ésima aportación.
    Para tramos sin condición:             siempre activo (primer tramo).
    """
    active: Optional[ContributionTranche] = None
    for tranche in tranches:
        if tranche.start_date is not None:
            if current_date >= tranche.start_date:
                active = tranche
        elif tranche.start_contribution_n is not None:
            # 1-based: activo cuando el próximo evento sea la N-ésima aportación
            if contribution_count + 1 >= tranche.start_contribution_n:
                active = tranche
        else:
            active = tranche  # sin condición = siempre activo
    return active


# ── Resultado de un paso ──────────────────────────────────────────────────────
@dataclass
class StepResult:
    """
    Resultado de un único paso (día de trading) del backtest.

    Attributes:
        date:             Fecha del paso.
        price:            Precio de cierre del activo.
        signal:           Señal generada por la estrategia (+1/0/-1).
        position:         Posición resultante (+1 largo / 0 plano / -1 corto).
        shares:           Número de participaciones en cartera (positivo = largo,
                          negativo = corto).
        cash:             Efectivo disponible tras la operación.
        equity:           Valor total de la cartera (cash + posición valorada).
        trade_executed:   True si se realizó una operación este paso.
        transaction_cost: Coste de transacción pagado (€).
        daily_return:     Retorno de la cartera respecto al día anterior.
        predicted_return: Retorno predicho por el modelo (puede ser None).
        predicted_prob:   Probabilidad de subida predicha (puede ser None).
        sizing_fraction:  Fracción del capital invertida.
    """
    date:             date
    price:            float
    signal:           int
    position:         int
    shares:           float
    cash:             float
    equity:           float
    trade_executed:   bool
    transaction_cost: float
    daily_return:     float
    predicted_return: Optional[float] = None
    predicted_prob:   Optional[float] = None
    sizing_fraction:  float           = 1.0


# ── Resultado completo del backtest ──────────────────────────────────────────
@dataclass
class BacktestResult:
    """
    Resultado completo del backtest con todas las métricas.
    """
    steps:               List[StepResult]
    metrics:             Dict[str, float]
    tax_summary:         Dict[str, float]
    equity_curve:        pd.Series
    benchmark_equity:    Optional[pd.Series]
    initial_capital:     float
    strategy_name:       str
    ticker:              str
    period_start:        date
    period_end:          date
    n_trades:            int
    n_long_trades:       int
    n_short_trades:      int
    n_close_trades:      int          # cierres de posición sin apertura nueva
    total_costs_eur:     float
    cost_commission_eur: float = 0.0
    cost_slippage_eur:   float = 0.0
    commission_bps_used: float = 0.0
    slippage_bps_used:   float = 0.0
    unrealized_pnl:               float = 0.0   # ganancia no realizada (force_liquidation=False)
    total_contributed:            float = 0.0   # capital inicial + todas las aportaciones
    n_contributions:              int   = 0     # número de aportaciones realizadas
    ttwrr:                        float = 0.0   # Time-Weighted Rate of Return (Modified Dietz)
    # ── Retiradas periódicas ───────────────────────────────────────────────
    total_withdrawn:              float = 0.0
    tax_impact_from_withdrawals:  float = 0.0
    contribution_events:          List[Dict[str, Any]] = field(default_factory=list)
    # ── Rentabilidad ajustada por flujos ───────────────────────────────────
    twr:                          float = 0.0   # Time-Weighted Return
    mwr:                          float = 0.0   # Money-Weighted Return (TIR)

    def summary(self) -> str:
        """Resumen legible del resultado."""
        lines = [
            f"═══ Backtest: {self.strategy_name} | {self.ticker} ═══",
            f"Período:          {self.period_start} → {self.period_end}",
            f"Capital inicial:  {self.initial_capital:,.2f}€",
            f"Capital final:    {self.metrics.get('final_equity_eur', 0):,.2f}€",
            f"Ganancia bruta:   {self.metrics.get('profit_eur', 0):+,.2f}€",
            f"──────────────────────────────────────────",
            f"Retorno total:    {self.metrics.get('total_return_pct', 0):+.2f}%",
            f"Retorno anual.:   {self.metrics.get('annualized_return_pct', 0):+.2f}%",
            f"Sharpe Ratio:     {self.metrics.get('sharpe_ratio', float('nan')):.4f}",
            f"Max Drawdown:     {self.metrics.get('max_drawdown_pct', 0):.2f}%",
            f"Calmar Ratio:     {self.metrics.get('calmar_ratio', float('nan')):.4f}",
            f"──────────────────────────────────────────",
            f"Operaciones:      {self.n_trades} total ({self.n_long_trades}L / {self.n_short_trades}C / {self.n_close_trades} cierres)",
            f"Costes trans.:    {self.total_costs_eur:.2f}€",
            f"──────────────────────────────────────────  FISCAL",
            f"Ganancia neta:    {self.tax_summary.get('net_gain_before_tax', 0):+,.2f}€",
            f"IRPF estimado:    {self.tax_summary.get('tax_due_eur', 0):,.2f}€",
            f"Tipo efectivo:    {self.tax_summary.get('effective_tax_rate', 0)*100:.2f}%",
            f"Ganancia neta AT: {self.tax_summary.get('net_gain_after_tax', 0):+,.2f}€",
        ]
        if "benchmark_total_return_pct" in self.metrics:
            beats = "✅" if self.metrics.get("beats_benchmark") else "❌"
            lines += [
                f"──────────────────────────────────────────  BENCHMARK",
                f"Bench. retorno:   {self.metrics.get('benchmark_total_return_pct', 0):+.2f}%",
                f"Exceso retorno:   {self.metrics.get('excess_return_pct', 0):+.2f}%  {beats}",
            ]
        if self.unrealized_pnl != 0.0:
            lines += [
                f"──────────────────────────────────────────  NO REALIZADO",
                f"Ganancia no realizada: {self.unrealized_pnl:+,.2f}€  "
                f"(impuesto diferido — no exigible hasta la venta real)",
            ]
        return "\n".join(lines)


# ── Motor de backtest ─────────────────────────────────────────────────────────

class BacktestEngine:
    """
    Motor de backtest con soporte para ejecución en lote y paso a paso.

    Uso en modo lote:
        result = run_backtest(prices, strategy, ...)

    Uso en modo paso a paso:
        engine = BacktestEngine(strategy, initial_capital=10_000)
        engine.reset(prices)
        for t in range(len(prices)):
            step_result = engine.step(t, predicted_return=..., predicted_prob=...)
        result = engine.finalize(benchmark_prices=...)

    Args:
        strategy:              Estrategia a usar.
        initial_capital:       Capital inicial en euros.
        sizing_method:         Método de position sizing.
        fixed_fraction:        Fracción fija para SizingMethod.FRACTION.
        kelly_half:            True = Kelly/2 (fraccionado), False = Kelly completo.
        allow_short:           True = puede abrir posiciones cortas.
        long_sizing_fraction:  Fracción del capital para posiciones largas.
        short_sizing_fraction: Fracción del capital para posiciones cortas.
        transaction_cost_rate: Coste por operación (fracción, e.g., 0.0001).
        ticker:                Identificador del activo (para logging/reportes).
    """

    def __init__(
        self,
        strategy: Strategy,
        initial_capital: float = 10_000.0,
        sizing_method: SizingMethod = SizingMethod.FULL,
        fixed_fraction: float = 1.0,
        kelly_half: bool = True,
        allow_short: bool = False,
        long_sizing_fraction: float = 1.0,
        short_sizing_fraction: float = 1.0,
        transaction_cost_rate: float = TRANSACTION_COST_RATE,
        ticker: str = "SPY",
        cost_model: TransactionCostModel = DEFAULT_COST_MODEL,
        granularity: str = "daily",
        horizon: int = 1,
    ) -> None:
        self.strategy              = strategy
        self.initial_capital       = initial_capital
        self.sizing_method         = sizing_method
        self.fixed_fraction        = fixed_fraction
        self.kelly_half            = kelly_half
        self.allow_short           = allow_short
        self.long_sizing_fraction  = long_sizing_fraction
        self.short_sizing_fraction = short_sizing_fraction
        self.ticker                = ticker
        # B8: granularidad/horizonte del modelo que genera predicted_return
        # -- necesarios para convertir la predicción (retorno a horizonte h
        # períodos) a un retorno diario equivalente antes de Kelly continuo,
        # que divide entre la varianza DIARIA de _asset_volatility.
        self.granularity            = granularity
        self.horizon                = max(1, int(horizon))
        # Si se pasa un cost_model, su tasa total sobreescribe transaction_cost_rate
        if cost_model is not None:
            self._cost_model       = cost_model
            self.transaction_cost_rate = cost_model.as_rate
        else:
            # Reconstruir un cost_model desde la tasa para el desglose
            commission_bps = transaction_cost_rate * 10_000
            from data_pipeline.backtest.transaction_costs import MIN_SLIPPAGE_BPS  # noqa: PLC0415
            slippage_bps   = max(MIN_SLIPPAGE_BPS, 0.0)
            self._cost_model = TransactionCostModel(
                commission_bps=commission_bps,
                slippage_bps=slippage_bps,
            )
            self.transaction_cost_rate = transaction_cost_rate
        # Acumuladores separados para desglose de costes
        self._total_commission: float = 0.0
        self._total_slippage:   float = 0.0

        # Estado interno (se inicializa en reset())
        self._prices:          Optional[pd.Series] = None
        self._cash:            float  = initial_capital
        self._shares:          float  = 0.0
        self._position:        int    = 0          # +1 / 0 / -1
        self._equity_history:  List[float] = []
        self._steps:           List[StepResult] = []
        self._daily_returns:   List[float] = []
        self._realized_gains:  List[float] = []
        self._total_costs:     float  = 0.0
        self._n_trades:        int    = 0
        self._n_long:          int    = 0
        self._n_short:         int    = 0
        self._n_close:         int    = 0
        self._wash_tracker:    WashSaleTracker = WashSaleTracker()
        # B5b: eventos de pérdida LONG (fecha, pérdida bruta, lot_ids
        # vendidos en la operación) pendientes de resolver contra la regla
        # anti-lavado en finalize(), con el registro COMPLETO de compras
        # ya conocido (ver WashSaleTracker.check_wash_sale, modo completo).
        # Sustituye al antiguo check_wash_sale() síncrono en cada venta,
        # que solo podía mirar hacia atrás y confundía la única compra de
        # un lote consigo misma al venderlo (bug del hueco de 28.046,15€).
        self._loss_events:     List[Tuple[date, float, List[int]]] = []
        self._hist_returns:    List[float] = []  # para Kelly adaptativo
        self._prev_equity:     float = initial_capital
        self._first_trade_date: Optional[pd.Timestamp] = None  # para benchmark justo
        self._short_entry_price: Optional[float] = None  # B5: precio apertura corto

        # ── Aportaciones periódicas ───────────────────────────────────────
        self._total_contributed:    float = initial_capital
        self._n_contributions:      int   = 0
        self._contribution_events:  List[Tuple[date, float]] = []
        # ── Retiradas periódicas ──────────────────────────────────────────
        self._total_withdrawn:              float = 0.0
        self._withdrawal_gains:             List[float] = []
        self._events_rich:                  List[Dict[str, Any]] = []

        # ── Corrección 2: advertencia Kelly in-sample ─────────────────────
        # kelly_half=False equivale a kelly_fraction=1.0 en la API antigua.
        # El Kelly calculado sobre datos históricos in-sample sobreestima el
        # sizing óptimo out-of-sample (MacLean, Thorp & Ziemba, 2011).
        if sizing_method == SizingMethod.KELLY and not kelly_half:
            logger.warning(
                "⚠ Kelly completo (kelly_half=False) activo. El Kelly calculado "
                "sobre datos históricos in-sample sobreestima el sizing óptimo "
                "out-of-sample. Se recomienda kelly_half=True (Kelly/2) o "
                "kelly_fraction=0.25 para uso real. "
                "Ref: MacLean, Thorp & Ziemba (2011)."
            )

    def _apply_cost(self, trade_value: float) -> float:
        """Aplica el coste al valor del trade, actualiza acumuladores y devuelve el coste total."""
        breakdown = self._cost_model.apply(abs(trade_value))
        self._total_commission += breakdown["commission"]
        self._total_slippage   += breakdown["slippage"]
        self._total_costs      += breakdown["total"]
        return breakdown["total"]

    def reset(self, prices: pd.Series) -> None:
        """
        Reinicia el estado del motor con una nueva serie de precios.
        Debe llamarse antes de iniciar un nuevo backtest paso a paso.

        Args:
            prices: Serie de precios con DatetimeIndex o índice de fechas.
        """
        self._prices           = prices.copy()
        self._cash             = self.initial_capital
        self._shares           = 0.0
        self._position         = 0
        self._equity_history   = []
        self._steps            = []
        self._daily_returns    = []
        self._realized_gains   = []
        self._total_costs      = 0.0
        self._total_commission = 0.0
        self._total_slippage   = 0.0
        self._n_trades         = 0
        self._n_long           = 0
        self._n_short          = 0
        self._n_close          = 0
        self._wash_tracker     = WashSaleTracker()
        self._loss_events      = []
        self._hist_returns     = []
        self._prev_equity      = self.initial_capital
        self._first_trade_date    = None
        self._short_entry_price   = None
        self._total_contributed             = self.initial_capital
        self._n_contributions               = 0
        self._contribution_events           = []
        self._total_withdrawn               = 0.0
        self._withdrawal_gains              = []
        self._events_rich                   = []
        logger.info(
            "BacktestEngine reiniciado: capital=%.2f€, ticker=%s, %d precios",
            self.initial_capital, self.ticker, len(prices),
        )

    def add_contribution(self, contribution_date: date, amount: float) -> None:
        """
        Añade una aportación periódica de capital al efectivo disponible.

        La aportación aumenta cash y _prev_equity para no distorsionar el
        retorno diario del día en que se realiza.
        """
        self._cash               += amount
        self._prev_equity        += amount
        self._total_contributed  += amount
        self._n_contributions    += 1
        self._contribution_events.append((contribution_date, amount))
        logger.debug(
            "Aportación periódica %s: +%.2f€ (total aportado: %.2f€)",
            contribution_date, amount, self._total_contributed,
        )

    def process_contribution_event(
        self,
        event_date: date,
        amount:     float,
        price:      float,
    ) -> Dict[str, Any]:
        """
        Procesa una aportación o retirada periódica al precio de cierre del día.

        Debe llamarse DESPUÉS de engine.step() del mismo día para que el
        precio y la posición ya estén actualizados.

        Para aportaciones (amount > 0):
          - BuyAndHold / MeanReversion: compra forzada de acciones al precio.
          - ModelSignal: añade al efectivo disponible.
        Para retiradas (amount < 0):
          - Venta forzada FIFO por el importe absoluto, independientemente
            de la estrategia. Registra la plusvalía/minusvalía generada.

        Returns:
            dict con {date, amount, type, shares, price}
        """
        event: Dict[str, Any] = {
            "date":   event_date.isoformat(),
            "amount": amount,
            "price":  price,
            "shares": 0.0,
        }

        if amount > 0:
            # ── Aportación ────────────────────────────────────────────────
            event["type"] = "contribution"
            self._total_contributed += amount
            self._n_contributions   += 1
            self._contribution_events.append((event_date, amount))  # para TTWRR

            if isinstance(self.strategy, (BuyAndHoldStrategy, MeanReversionStrategy)):
                # Compra forzada inmediata al precio de cierre
                if price > 0:
                    cost          = self._apply_cost(amount)
                    net_amount    = amount - cost
                    shares_bought = net_amount / price
                    cost_per_share = price * (1 + self.transaction_cost_rate)
                    self._shares  += shares_bought
                    self._wash_tracker.open_lot(
                        buy_date=event_date,
                        shares=shares_bought,
                        cost_per_share=cost_per_share,
                    )
                    if self._position == 0 and shares_bought > 0:
                        self._position = Signal.LONG
                        if self._first_trade_date is None:
                            self._first_trade_date = pd.Timestamp(event_date)
                    event["shares"] = round(shares_bought, 6)
            elif self._position == Signal.LONG and price > 0:
                # B10: ModelSignal con posición LARGA ya abierta -- reinvertir
                # la aportación aplicando el sizing_fraction VIGENTE (el
                # mismo que usó el motor al abrir/mantener la posición,
                # leído del último StepResult, que process_contribution_event
                # siempre se llama DESPUÉS de step() del mismo día). Antes,
                # toda aportación con LONG abierto se acumulaba íntegra en
                # cash y quedaba fuera de mercado mientras la posición
                # seguía abierta -- el motor solo re-dimensiona al ABRIR una
                # posición, nunca mientras se mantiene la misma señal, así
                # que sin este reinvertido el cash ocioso solo podía crecer
                # (diagnóstico: ~18% del equity en promedio en una racha
                # LONG larga con aportaciones mensuales, ver diagnóstico
                # previo a este fix). Con SHORT o FLAT no hay una posición
                # LARGA que "engordar" -- se mantiene en cash, igual que
                # antes.
                sizing_fraction = (
                    self._steps[-1].sizing_fraction if self._steps else 1.0
                )
                amount_to_invest = amount * sizing_fraction
                amount_to_cash   = amount - amount_to_invest
                if amount_to_invest > 0:
                    cost          = self._apply_cost(amount_to_invest)
                    net_amount    = amount_to_invest - cost
                    shares_bought = net_amount / price
                    cost_per_share = price * (1 + self.transaction_cost_rate)
                    self._shares  += shares_bought
                    self._wash_tracker.open_lot(
                        buy_date=event_date,
                        shares=shares_bought,
                        cost_per_share=cost_per_share,
                    )
                    event["shares"] = round(shares_bought, 6)
                self._cash += amount_to_cash
            else:
                # SHORT o FLAT: añadir al efectivo; la estrategia decide
                # cuándo abrir posición con él.
                self._cash += amount

            # Ajustar prev_equity para que el retorno del día siguiente
            # no incluya artificialmente la aportación
            self._prev_equity += amount

        else:
            # ── Retirada ──────────────────────────────────────────────────
            event["type"] = "withdrawal"
            amount_to_withdraw = abs(amount)

            if self._position == Signal.LONG and self._shares > 0 and price > 0:
                max_value      = self._shares * price
                actual_amount  = min(amount_to_withdraw, max_value)
                shares_to_sell = actual_amount / price

                cost = self._apply_cost(shares_to_sell * price)

                gain_raw, _def_rel, consumed_lot_ids = self._wash_tracker.close_lots_fifo(
                    sell_date=event_date,
                    shares_to_sell=shares_to_sell,
                    sell_price_per_share=price * (1 - self.transaction_cost_rate),
                )
                # B5b: la clasificación anti-lavado (¿hubo recompra
                # genuina, excluyendo el propio lote vendido?) se resuelve
                # en finalize(), con el registro completo de compras ya
                # conocido -- ver self._loss_events y WashSaleTracker.
                # check_wash_sale (modo completo).
                if gain_raw < 0:
                    self._loss_events.append((event_date, gain_raw, consumed_lot_ids))

                # Ganancias de retirada en lista separada (no mezclar con
                # _realized_gains que está alineado 1:1 con _steps). Valor
                # BRUTO -- el ajuste anti-lavado, si aplica, se resuelve en
                # finalize() (ver arriba).
                self._withdrawal_gains.append(gain_raw)

                proceeds       = actual_amount - cost
                self._cash    += proceeds
                self._shares  -= shares_to_sell

                if self._shares <= 1e-9:
                    self._shares   = 0.0
                    self._position = 0

                self._total_withdrawn += actual_amount
                # Flujo negativo para TTWRR (capital que sale de la cartera)
                self._contribution_events.append((event_date, -actual_amount))

                # Ajustar prev_equity (la cartera vale menos tras la retirada)
                self._prev_equity = max(0.0, self._prev_equity - actual_amount)

                event["shares"] = round(shares_to_sell, 6)
                event["amount"] = round(-actual_amount, 2)
            else:
                # No hay acciones suficientes para la retirada
                event["amount"] = 0.0

            logger.debug(
                "Retirada %s: %.2f€ solicitados, %.2f acciones vendidas",
                event_date, amount_to_withdraw, event.get("shares", 0.0),
            )

        self._events_rich.append(event)
        return event

    def _asset_volatility(self, t: int, window: int = 21) -> Optional[float]:
        """
        Desviación típica de los retornos simples del ACTIVO (self._prices)
        en los últimos `window` períodos hasta t (inclusive).

        A diferencia de _hist_returns (retorno de la cartera simulada, que es
        0 si no hay posición abierta), esta serie existe desde el primer día
        con independencia de si la cartera ha invertido — evita el lock de
        Kelly a fracción 0 permanente. Sin lookahead: solo usa precios <= t.
        """
        start = max(0, t - window)
        window_prices = self._prices.iloc[start : t + 1]
        asset_returns = window_prices.pct_change().dropna()
        if len(asset_returns) < 5:
            return None
        return float(np.std(asset_returns.to_numpy()))

    def step(
        self,
        t: int,
        predicted_return: Optional[float] = None,
        predicted_prob:   Optional[float] = None,
        step_date:        Optional[date]  = None,
    ) -> StepResult:
        """
        Avanza un paso (día) del backtest.

        Args:
            t:                Índice del paso en la serie de precios.
            predicted_return: Retorno predicho por el modelo para este paso.
            predicted_prob:   Probabilidad de subida (clasificación).
            step_date:        Fecha del paso (si es None, se infiere del índice de precios).

        Returns:
            StepResult con el estado de la cartera tras el paso.
        """
        if self._prices is None:
            raise RuntimeError("Llamar a reset() antes de step().")

        price = float(self._prices.iloc[t])

        # Inferir fecha
        if step_date is None:
            idx = self._prices.index[t]
            step_date = idx.date() if hasattr(idx, "date") else date.fromisoformat(str(idx)[:10])

        # ── Generar señal ─────────────────────────────────────────────────
        signal = self.strategy.signal(
            t=t,
            prices=self._prices,
            predicted_return=predicted_return,
            predicted_prob=predicted_prob,
        )

        # ── Calcular fraction de sizing ───────────────────────────────────
        kelly_params = {}
        if self.sizing_method == SizingMethod.KELLY and len(self._hist_returns) >= 20:
            kelly_params = estimate_kelly_params_from_history(
                np.array(self._hist_returns[-60:])  # últimas 60 obs para adaptativo
            )

        # Kelly continuo necesita la volatilidad del ACTIVO, no de la cartera:
        # _hist_returns es el retorno de la propia cartera simulada, que vale
        # 0 mientras no haya posición abierta (equity=cash constante). Usarlo
        # como sigma crea un lock irreversible (sin posición → vol=0 → f*=0 →
        # sin posición para siempre). Los retornos del precio (self._prices)
        # existen desde el día 1 con independencia del estado de la cartera.
        # B4: dirección de la operación para Kelly continuo -- sin esto,
        # f*=predicted_return/volatility² sale siempre negativo para SHORT
        # (predicted_return<0 es la única condición bajo la que
        # ModelSignalStrategy emite SHORT) y compute_fraction lo capa a 0.0,
        # abriendo un corto de tamaño económico cero. Ver sizing.py::_kelly_fraction.
        direction = -1 if signal == Signal.SHORT else 1

        # B8: unidades coherentes -- predicted_return es un retorno a
        # horizonte self.horizon períodos de self.granularity (p.ej. 1
        # semana, 3 meses), mientras que _asset_volatility(t) es SIEMPRE una
        # desviación típica de retornos DIARIOS (self._prices es la serie de
        # cierres diaria). Dividir directamente un retorno semanal/mensual
        # entre una varianza diaria infla f* sin sentido económico. Se
        # convierte predicted_return a un retorno diario equivalente
        # (aproximación lineal: return_horizonte / días_cubiertos) SOLO para
        # este cálculo -- la señal de la estrategia (ModelSignalStrategy,
        # calibrada contra el retorno del modelo tal cual) y el StepResult
        # reportado siguen usando predicted_return sin convertir.
        kelly_predicted_return = predicted_return
        if predicted_return is not None:
            days_covered = self.horizon * _DAYS_PER_PERIOD.get(self.granularity, 1)
            kelly_predicted_return = predicted_return / days_covered

        sizing_fraction = compute_fraction(
            self.sizing_method,
            fixed_fraction=self.fixed_fraction,
            kelly_half=self.kelly_half,
            predicted_return=kelly_predicted_return,
            volatility=self._asset_volatility(t),
            direction=direction,
            **kelly_params,
        )

        # Ajustar fracción según dirección
        if signal == Signal.SHORT:
            sizing_fraction = min(sizing_fraction, self.short_sizing_fraction)
        elif signal == Signal.LONG:
            sizing_fraction = min(sizing_fraction, self.long_sizing_fraction)

        # ── Ejecutar operación ────────────────────────────────────────────
        trade_executed = False
        transaction_cost = 0.0
        realized_gain = 0.0

        if signal != Signal.FLAT and int(signal) != self._position:
            # Hay cambio de posición → ejecutar operación
            trade_executed = True
            self._n_trades += 1

            # 1) Cerrar posición existente
            if self._position != 0 and self._shares != 0:
                close_value = abs(self._shares) * price
                cost = self._apply_cost(close_value)
                transaction_cost += cost

                if self._position == Signal.LONG:
                    # Venta de largo
                    sell_proceeds = close_value - cost
                    gain_raw, _def_rel, consumed_lot_ids = self._wash_tracker.close_lots_fifo(
                        sell_date=step_date,
                        shares_to_sell=self._shares,
                        sell_price_per_share=_net_sell_price(price, self.transaction_cost_rate),
                    )
                    # B5b: valor BRUTO -- la clasificación anti-lavado
                    # (recompra genuina, excluyendo este mismo lote) se
                    # resuelve en finalize() con el registro completo de
                    # compras, no aquí de forma síncrona (ver _loss_events).
                    realized_gain += gain_raw
                    if gain_raw < 0:
                        self._loss_events.append((step_date, gain_raw, consumed_lot_ids))
                    self._cash += sell_proceeds

                elif self._position == Signal.SHORT:
                    # Recompra de corto al cambiar de posición (B5)
                    buy_back_cost = abs(self._shares) * price + cost
                    self._cash -= buy_back_cost
                    # Acumular en realized_gain: el único append lo hace la
                    # línea de registro al final de step() — evita doble escritura.
                    if self._short_entry_price is not None:
                        realized_gain += (
                            (self._short_entry_price - price)
                            * abs(self._shares) - cost
                        )
                    self._short_entry_price = None

                self._shares = 0.0

            # 2) Abrir nueva posición
            capital_to_invest = self._cash * sizing_fraction

            if signal == Signal.SHORT and not self.allow_short:
                signal = Signal.FLAT
                self._position = 0
                trade_executed = False
                self._n_trades -= 1  # revertir el incremento anterior
            elif signal == Signal.LONG:
                buy_cost = self._apply_cost(capital_to_invest)
                transaction_cost += buy_cost
                shares_bought = (capital_to_invest - buy_cost) / price
                if abs(shares_bought) < _GHOST_POSITION_EPSILON_SHARES:
                    # B9: posición fantasma -- sizing_fraction=0.0 o cash~0€
                    # dejan shares_bought~0. No marcar como abierta: si se
                    # registrara self._position=LONG con shares=0, el motor
                    # solo re-dimensiona al ABRIR una posición (no mientras
                    # se mantiene la misma señal, ver comentario más abajo
                    # en _asset_volatility/kelly), así que la posición
                    # quedaría con exposición cero congelada indefinidamente.
                    # Se queda FLAT para que el siguiente step() reintente
                    # con cash/sizing_fraction ya actualizados.
                    signal = Signal.FLAT
                    self._position = 0
                    trade_executed = False
                    self._n_trades -= 1  # revertir el incremento anterior
                else:
                    cost_per_share = price * (1 + self.transaction_cost_rate)
                    self._shares = shares_bought
                    self._cash -= capital_to_invest
                    self._wash_tracker.open_lot(
                        buy_date=step_date,
                        shares=shares_bought,
                        cost_per_share=cost_per_share,
                    )
                    self._n_long += 1
                    self._position = Signal.LONG
                    # ── C6: registrar fecha del primer trade para benchmark justo
                    if self._first_trade_date is None:
                        self._first_trade_date = pd.Timestamp(step_date)

            elif signal == Signal.SHORT:
                short_cost = self._apply_cost(capital_to_invest)
                transaction_cost += short_cost
                shares_shorted = (capital_to_invest - short_cost) / price
                if abs(shares_shorted) < _GHOST_POSITION_EPSILON_SHARES:
                    # B9: mismo caso que LONG arriba, aplicado al corto.
                    signal = Signal.FLAT
                    self._position = 0
                    trade_executed = False
                    self._n_trades -= 1  # revertir el incremento anterior
                else:
                    # Para cortos: shares negativo, cash aumenta (recibimos el valor)
                    self._shares = -shares_shorted
                    self._cash += (capital_to_invest - short_cost)
                    self._short_entry_price = price  # B5
                    self._n_short += 1
                    self._position = Signal.SHORT
                    # B8: registrar primer trade aunque sea corto
                    if self._first_trade_date is None:
                        self._first_trade_date = pd.Timestamp(step_date)

        elif signal == Signal.FLAT and self._position != 0:
            # Señal plana → cerrar posición
            trade_executed = True
            self._n_trades += 1
            self._n_close += 1
            close_value = abs(self._shares) * price
            cost = self._apply_cost(close_value)
            transaction_cost += cost

            if self._position == Signal.LONG:
                gain_raw, _def_rel, consumed_lot_ids = self._wash_tracker.close_lots_fifo(
                    sell_date=step_date,
                    shares_to_sell=self._shares,
                    sell_price_per_share=_net_sell_price(price, self.transaction_cost_rate),
                )
                # B5b: ver comentario equivalente más arriba (cierre por
                # cambio de posición) -- valor bruto, clasificación
                # anti-lavado resuelta en finalize().
                realized_gain += gain_raw
                if gain_raw < 0:
                    self._loss_events.append((step_date, gain_raw, consumed_lot_ids))
                self._cash += close_value - cost
            elif self._position == Signal.SHORT:
                self._cash -= abs(self._shares) * price + cost
                # B5: P&L del corto cerrado por señal FLAT.
                # Usar realized_gain += para que el único append sea la
                # línea de registro al final de step() — evita doble escritura.
                if self._short_entry_price is not None:
                    realized_gain += (
                        (self._short_entry_price - price)
                        * abs(self._shares) - cost
                    )
                self._short_entry_price = None

            self._shares   = 0.0
            self._position = 0

        # ── Calcular equity del día ────────────────────────────────────────
        if self._position == Signal.LONG:
            equity = self._cash + self._shares * price
        elif self._position == Signal.SHORT:
            # Para corto: equity = cash + (precio_entrada - precio_actual) * |shares|
            # Simplificamos: equity = cash de apertura + P&L del corto
            # El cash ya refleja el ingreso de la venta en corto
            equity = self._cash - abs(self._shares) * price
        else:
            equity = self._cash

        equity = max(equity, 0.0)  # no permitir equity negativo (riesgo controlado)

        # ── Registrar resultados ──────────────────────────────────────────
        self._realized_gains.append(realized_gain)
        self._equity_history.append(equity)

        daily_return = (equity / self._prev_equity - 1) if self._prev_equity > 0 else 0.0
        self._daily_returns.append(daily_return)
        self._hist_returns.append(daily_return)
        self._prev_equity = equity

        result = StepResult(
            date=step_date,
            price=price,
            signal=int(signal),
            position=self._position,
            shares=self._shares,
            cash=self._cash,
            equity=equity,
            trade_executed=trade_executed,
            transaction_cost=transaction_cost,
            daily_return=daily_return,
            predicted_return=predicted_return,
            predicted_prob=predicted_prob,
            sizing_fraction=sizing_fraction,
        )
        self._steps.append(result)
        return result

    def finalize(
        self,
        benchmark_prices:  Optional[pd.Series] = None,
        force_liquidation: bool = True,
        granularity:       str  = "daily",
        tax_regime:        Optional[TaxRegime] = None,
    ) -> BacktestResult:
        """
        Cierra el backtest y genera el resultado completo con métricas,
        análisis fiscal y comparación con benchmark.

        Args:
            benchmark_prices:  Precios del benchmark (buy & hold). Si None,
                               no se calcula la comparación. Se recorta a
                               partir del primer trade de la estrategia para
                               una comparación temporal justa (Corrección 6).
            force_liquidation: Si True (default), la posición abierta al final
                               se liquida al último precio y se incluye en
                               tax_due. Si False, se reporta como
                               unrealized_pnl y NO se incluye en impuestos
                               (correcto para modo forward donde el precio
                               final es sintético).
            granularity:       'daily' | 'weekly' | 'monthly'. B1: YA NO
                               afecta al cálculo de Sharpe/Calmar/retorno
                               anualizado -- esos siempre usan periods_per_year
                               =252 porque la curva de equity real es diaria
                               (ver comentario junto a compute_all_metrics
                               más abajo). Se conserva como parámetro solo
                               por compatibilidad de firma con los llamadores
                               existentes (p.ej. api/routers/backtest.py, que
                               sigue necesitando `granularity` para resamplear
                               features/predicciones antes de llegar aquí).

        Returns:
            BacktestResult con todas las métricas.
        """
        if not self._steps:
            raise RuntimeError("No hay pasos registrados. Ejecutar al menos un step().")

        # Cerrar posición abierta al final
        unrealized_pnl = 0.0
        if self._position != 0 and self._shares != 0 and self._prices is not None:
            last_price = float(self._prices.iloc[-1])
            last_date  = self._steps[-1].date

            if force_liquidation:
                # ── C4: liquidación forzada — incluir en ganancia realizada ─
                close_value = abs(self._shares) * last_price
                cost = self._apply_cost(close_value)
                if self._position == Signal.LONG:
                    # FIX: la base imponible debe descontar el coste de venta,
                    # igual que el cierre normal en step() (_net_sell_price) —
                    # antes usaba last_price crudo y sobreestimaba la ganancia
                    # fiscal en, aproximadamente, el coste de la venta forzada.
                    # El cash real (más abajo, close_value - cost) ya era correcto.
                    gain_raw, _def_rel, consumed_lot_ids = self._wash_tracker.close_lots_fifo(
                        sell_date=last_date,
                        shares_to_sell=self._shares,
                        sell_price_per_share=_net_sell_price(last_price, self.transaction_cost_rate),
                    )
                    self._realized_gains.append(gain_raw)
                    # B5b: la liquidación forzada al final del backtest
                    # tampoco comprobaba nunca la regla anti-lavado (gap
                    # adicional detectado en el diagnóstico) -- ahora
                    # alimenta el mismo _loss_events resuelto en finalize().
                    if gain_raw < 0:
                        self._loss_events.append((last_date, gain_raw, consumed_lot_ids))
                    self._cash += close_value - cost
                elif self._position == Signal.SHORT:
                    self._cash -= abs(self._shares) * last_price + cost
                    # B5: registrar P&L del corto liquidado al final
                    if self._short_entry_price is not None:
                        short_gain = (
                            (self._short_entry_price - last_price)
                            * abs(self._shares) - cost
                        )
                    else:
                        short_gain = 0.0
                    self._realized_gains.append(short_gain)
                # Actualizar equity del último step para reflejar el cierre
                final_equity = max(self._cash, 0.0)
                if self._equity_history:
                    self._equity_history[-1] = final_equity
                if self._steps:
                    last = self._steps[-1]
                    self._steps[-1] = StepResult(
                        date=last.date, price=last.price, signal=last.signal,
                        position=0, shares=0.0, cash=self._cash,
                        equity=final_equity, trade_executed=True,
                        transaction_cost=last.transaction_cost + cost,
                        daily_return=last.daily_return,
                        predicted_return=last.predicted_return,
                        predicted_prob=last.predicted_prob,
                        sizing_fraction=last.sizing_fraction,
                    )
            else:
                # ── C4: solo reportar como no realizado — NO tocar tax ────
                if self._position == Signal.LONG:
                    # Ganancia no realizada = valor_mercado - coste_entrada
                    cost_basis = sum(
                        lot.cost_per_share * lot.shares
                        for lot in self._wash_tracker.lots
                    )
                    unrealized_pnl = round(
                        self._shares * last_price - cost_basis, 2
                    )
                elif self._position == Signal.SHORT:
                    # B6: P&L no realizado del corto.
                    # Con precio de entrada almacenado: cálculo directo.
                    # Sin él: aproximación equity_actual - capital_inicial.
                    if self._short_entry_price is not None:
                        unrealized_pnl = round(
                            (self._short_entry_price - last_price)
                            * abs(self._shares), 2
                        )
                    else:
                        current_equity = self._cash - abs(self._shares) * last_price
                        unrealized_pnl = round(
                            current_equity - self.initial_capital, 2
                        )
                logger.info(
                    "force_liquidation=False: posición %s abierta (%g acciones × %.2f€). "
                    "Ganancia no realizada: %.2f€. Impuesto diferido.",
                    "LARGO" if self._position == Signal.LONG else "CORTO",
                    self._shares, last_price, unrealized_pnl,
                )

            self._shares   = 0.0
            self._position = 0

        equity_curve = pd.Series(
            self._equity_history,
            index=[s.date for s in self._steps],
            name="equity",
        )

        # Benchmark buy & hold
        benchmark_equity: Optional[pd.Series] = None
        if benchmark_prices is not None:
            bm = benchmark_prices.reindex(
                pd.DatetimeIndex([pd.Timestamp(s.date) for s in self._steps]),
                method="ffill",
            )
            bm_returns = bm.pct_change().fillna(0)
            bm_equity  = self.initial_capital * (1 + bm_returns).cumprod()
            benchmark_equity = pd.Series(
                bm_equity.values,
                index=[s.date for s in self._steps],
                name="benchmark_equity",
            )

        daily_ret_series = pd.Series(
            self._daily_returns,
            index=[s.date for s in self._steps],
        )

        # B1: compute_all_metrics SIEMPRE se llama con granularity="daily"
        # (periods_per_year=252), sea cual sea el `granularity` recibido por
        # finalize(). equity_curve y daily_ret_series se construyen arriba a
        # partir de un StepResult por cada fila de `prices` (ver reset()/
        # step()), y `prices` son siempre precios de cierre DIARIOS (ver
        # api/routers/backtest.py::_load_prices, que ignora `granularity` al
        # cargar de market_features) -- independientemente de la estrategia
        # o del modelo usado. `granularity` solo gobierna el resample de
        # features y predicciones aguas arriba, en _load_model_predictions,
        # nunca la frecuencia real de la curva de equity. Pasar el
        # `granularity` del request aquí (como se hacía antes) usaba
        # sqrt(52) o sqrt(12) en vez de sqrt(252) sobre una serie que en
        # realidad tiene ~252 observaciones/año, deflactando Sharpe/Calmar/
        # annualized_return de forma artificial para cualquier backtest de
        # un modelo weekly/monthly. Ver metrics.py:sharpe_ratio docstring.
        metrics = compute_all_metrics(
            equity_curve=equity_curve,
            daily_returns=daily_ret_series,
            benchmark_equity=benchmark_equity,
            initial_capital=self.initial_capital,
            granularity="daily",
            first_trade_date=self._first_trade_date,
            total_contributed=self._total_contributed,
        )

        # ── B5b/c: regla anti-lavado, pasada completa ──────────────────────
        # self._realized_gains/_withdrawal_gains ya son valores BRUTOS (ver
        # step()/process_contribution_event()/liquidación forzada arriba):
        # ya no se difiere nada de forma síncrona durante el recorrido. Aquí,
        # con el registro COMPLETO de compras del backtest ya conocido
        # (self._wash_tracker.purchase_log), se resuelve cada pérdida
        # pendiente en self._loss_events contra la regla anti-lavado real
        # (excluyendo el lote que se vende, mirando ±WASH_SALE_DAYS días --
        # ver WashSaleTracker.check_wash_sale, modo completo). El importe
        # que resulte diferido se confirma inmediatamente como computable
        # vía expire_pending_losses() (B5c: antes nunca se llamaba desde el
        # motor, así que una pérdida diferida sin lote que la absorbiera
        # quedaba excluida del cómputo fiscal para siempre -- la causa
        # confirmada del hueco de 28.046,15€ entre net_gain_before_tax y
        # final_capital-aportado, ver AUDITORIA_B5.md). Los dos importes son
        # iguales por construcción (nada más puede absorber la pérdida entre
        # el momento en que se marca diferida y el cierre del backtest), así
        # que el ajuste neto sobre self._realized_gains/_withdrawal_gains es
        # 0 -- se calculan igualmente, de forma explícita, para dejar
        # constancia auditable de qué operaciones activaron la regla (los
        # importes se exponen en tax_summary como diagnóstico) en vez de
        # depender de una cancelación aritmética implícita.
        wash_sale_deferred_eur = 0.0
        wash_sale_flagged_dates: List[str] = []
        for loss_date, loss_amount, consumed_lot_ids in self._loss_events:
            _, deferred = self._wash_tracker.check_wash_sale(
                sell_date=loss_date, sell_loss=loss_amount,
                excluded_lot_ids=consumed_lot_ids,
            )
            if deferred > 0:
                wash_sale_deferred_eur += deferred
                wash_sale_flagged_dates.append(loss_date.isoformat())

        finalize_date = self._steps[-1].date if self._steps else date.today()
        wash_sale_confirmed_eur = self._wash_tracker.expire_pending_losses(as_of_date=finalize_date)

        # ── Cálculo fiscal ────────────────────────────────────────────────
        # Combinar ganancias de la estrategia + ganancias de retiradas
        strategy_pnl   = list(self._realized_gains)
        withdrawal_pnl = list(self._withdrawal_gains)
        all_pnl        = strategy_pnl + withdrawal_pnl

        tax_from_withdrawals = 0.0
        if tax_regime is not None:
            calc   = TaxCalculator(tax_regime)
            gains  = [x for x in all_pnl if x > 0]
            losses = [x for x in all_pnl if x < 0]
            _tr    = calc.compute_tax_due(gains, losses)
            tax_summary = {
                "regime":              _tr["regime"],
                "gross_gain_eur":      _tr["gross_gain"],
                "gross_loss_eur":      _tr["gross_loss"],
                "net_gain_before_tax": _tr["net_gain"],
                "tax_due_eur":         _tr["tax_due"],
                "effective_tax_rate":  _tr["effective_rate"],
                "net_gain_after_tax":  _tr["net_after_tax"],
                "tax_breakdown":       _tr["breakdown"],
            }
            # Estimar impuesto atribuible a las retiradas
            if withdrawal_pnl:
                wd_gains  = [x for x in withdrawal_pnl if x > 0]
                wd_losses = [x for x in withdrawal_pnl if x < 0]
                _wd_tr    = calc.compute_tax_due(wd_gains, wd_losses)
                tax_from_withdrawals = _wd_tr["tax_due"]
        else:
            tax_summary = compute_tax_summary(
                realized_gains=all_pnl,
                deferred_losses_released=[],
            )
        tax_summary["wash_sale_deferred_eur"]  = round(wash_sale_deferred_eur, 2)
        tax_summary["wash_sale_confirmed_eur"] = round(wash_sale_confirmed_eur, 2)
        tax_summary["wash_sale_flagged_dates"] = wash_sale_flagged_dates
        # Ajustar equity final por impuestos
        final_after_tax = equity_curve.iloc[-1] - tax_summary.get("tax_due_eur", 0.0)
        tax_summary["final_equity_after_tax"] = round(final_after_tax, 2)

        # Cablear excess_return_net_pct: ganancia neta de la estrategia vs BH ambas después de impuestos
        if benchmark_equity is not None:
            bm_profit = float(benchmark_equity.iloc[-1] - self.initial_capital)
            if tax_regime is not None:
                _bm_gains  = [bm_profit] if bm_profit > 0 else []
                _bm_losses = [bm_profit] if bm_profit < 0 else []
                bm_net_after_tax = calc.compute_tax_due(_bm_gains, _bm_losses)["net_after_tax"]
            else:
                bm_net_after_tax = compute_tax_summary(
                    realized_gains=[bm_profit] if bm_profit > 0 else [],
                    deferred_losses_released=[],
                )["net_gain_after_tax"]
            strat_net = float(tax_summary.get("net_gain_after_tax", 0.0))
            metrics["excess_return_net_pct"] = round(
                (strat_net - bm_net_after_tax) / self.initial_capital * 100, 4
            )

        # ── TTWRR (Modified Dietz) ─────────────────────────────────────────
        bmv = self.initial_capital
        emv = float(equity_curve.iloc[-1])
        if self._n_contributions > 0:
            period_dates = [s.date for s in self._steps]
            t0 = period_dates[0]
            tT = period_dates[-1]
            T  = max((tT - t0).days, 1)
            cf_total     = sum(amt for _, amt in self._contribution_events)
            weighted_cf  = sum(
                ((tT - dt).days / T) * amt
                for dt, amt in self._contribution_events
            )
            denom = bmv + weighted_cf
            ttwrr = float((emv - bmv - cf_total) / denom) if denom > 0 else 0.0
        else:
            ttwrr = float((emv - bmv) / bmv) if bmv > 0 else 0.0

        # ── TWR (sub-período) y MWR (TIR anualizada) ──────────────────────
        # Convertir equity_curve (pd.Series) a la lista de dicts esperada
        eq_list: List[Dict[str, Any]] = [
            {"date": str(d), "portfolio_value": float(v)}
            for d, v in zip(equity_curve.index, equity_curve.values)
        ]
        events_for_twr = list(self._events_rich)  # ya tienen date/amount/price
        twr_val = calculate_twr(eq_list, events_for_twr)
        mwr_val = calculate_mwr(eq_list, events_for_twr, self.initial_capital)

        period_dates = [s.date for s in self._steps]

        return BacktestResult(
            steps=self._steps,
            metrics=metrics,
            tax_summary=tax_summary,
            equity_curve=equity_curve,
            benchmark_equity=benchmark_equity,
            initial_capital=self.initial_capital,
            strategy_name=self.strategy.name,
            ticker=self.ticker,
            period_start=min(period_dates),
            period_end=max(period_dates),
            n_trades=self._n_trades,
            n_long_trades=self._n_long,
            n_short_trades=self._n_short,
            n_close_trades=self._n_close,
            total_costs_eur=self._total_costs,
            cost_commission_eur=round(self._total_commission, 4),
            cost_slippage_eur=round(self._total_slippage, 4),
            commission_bps_used=self._cost_model.commission_bps,
            slippage_bps_used=self._cost_model.slippage_bps,
            unrealized_pnl=unrealized_pnl,
            total_contributed=round(self._total_contributed, 2),
            n_contributions=self._n_contributions,
            ttwrr=round(ttwrr, 6),
            total_withdrawn=round(self._total_withdrawn, 2),
            tax_impact_from_withdrawals=round(tax_from_withdrawals, 2),
            contribution_events=list(self._events_rich),
            twr=round(twr_val, 6),
            mwr=round(mwr_val, 6),
        )


# ── Funciones de conveniencia de alto nivel ───────────────────────────────────

def run_backtest(
    prices: pd.Series,
    strategy: Strategy,
    *,
    initial_capital: float = 10_000.0,
    sizing_method: SizingMethod = SizingMethod.FULL,
    fixed_fraction: float = 1.0,
    kelly_half: bool = True,
    allow_short: bool = False,
    long_sizing_fraction: float = 1.0,
    short_sizing_fraction: float = 1.0,
    transaction_cost_rate: float = TRANSACTION_COST_RATE,
    cost_model: TransactionCostModel = DEFAULT_COST_MODEL,
    predicted_returns: Optional[pd.Series] = None,
    predicted_probs:   Optional[pd.Series] = None,
    benchmark_prices:  Optional[pd.Series] = None,
    ticker: str = "SPY",
    force_liquidation: bool = True,
    granularity: str = "daily",
    horizon: int = 1,
    periodic_contribution:  Optional[PeriodicContribution]         = None,
    contribution_schedule:  Optional[PeriodicContributionSchedule] = None,
    tax_regime: Optional[TaxRegime] = None,
) -> BacktestResult:
    """
    Ejecuta el backtest en modo lote (batch) sobre un período completo.

    Args:
        prices:               Serie de precios con DatetimeIndex.
        strategy:             Estrategia a ejecutar.
        initial_capital:      Capital inicial en euros.
        sizing_method:        Método de position sizing.
        fixed_fraction:       Fracción fija para SizingMethod.FRACTION.
        kelly_half:           True = Kelly/2 (fraccionado).
        allow_short:          Permitir posiciones cortas.
        long_sizing_fraction: Fracción máxima del capital para largos.
        short_sizing_fraction:Fracción máxima del capital para cortos.
        transaction_cost_rate:Coste por operación (fracción). Ignorado si cost_model se pasa.
        cost_model:           TransactionCostModel con commission_bps y slippage_bps.
                              Sobreescribe transaction_cost_rate. Default: DEFAULT_COST_MODEL
                              (5 bps comisión + 2 bps slippage = 7 bps all-in).
        predicted_returns:    Serie de retornos predichos (índice = fecha).
        predicted_probs:      Serie de probabilidades predichas (clasificación).
        benchmark_prices:     Precios del benchmark buy & hold.
        ticker:               Ticker del activo.

    Returns:
        BacktestResult con métricas completas y desglose de costes.
    """
    engine = BacktestEngine(
        strategy=strategy,
        initial_capital=initial_capital,
        sizing_method=sizing_method,
        fixed_fraction=fixed_fraction,
        kelly_half=kelly_half,
        allow_short=allow_short,
        long_sizing_fraction=long_sizing_fraction,
        short_sizing_fraction=short_sizing_fraction,
        transaction_cost_rate=transaction_cost_rate,
        cost_model=cost_model,
        ticker=ticker,
        granularity=granularity,
        horizon=horizon,
    )
    engine.reset(prices)

    # B3: primer día de cotización real de cada (año, mes), calculado una
    # sola vez a partir de `prices.index` — ver _first_trading_day_by_month.
    # _is_contribution_date compara contra este calendario real, no contra
    # el calendario civil, en las dos rutas de abajo (legacy y tramos).
    trading_days_by_month = _first_trading_day_by_month(prices.index)

    contrib_start: Optional[date] = None
    if periodic_contribution is not None:
        contrib_start = periodic_contribution.start_date or (
            prices.index[0].date() if hasattr(prices.index[0], "date")
            else date.fromisoformat(str(prices.index[0])[:10])
        )

    # Contador de eventos de aportación/retirada para tramos con start_contribution_n
    schedule_event_count: int = 0

    # Persistencia de señal entre días sin predicción nueva.
    # Modelos semanales/mensuales solo tienen predicción en días concretos
    # (e.g. viernes para weekly). Sin persistencia, en días sin predicción
    # ModelSignalStrategy devuelve FLAT y cierra la posición al día siguiente,
    # reduciendo el holding real a 1 día en vez de la semana/mes predichos.
    # Para modelos diarios no hay cambio: siempre hay predicción → last_pred_ret
    # se actualiza cada día y el comportamiento es idéntico al anterior.
    last_pred_ret:  Optional[float] = None
    last_pred_prob: Optional[float] = None

    for t in range(len(prices)):
        idx      = prices.index[t]
        dt       = idx.date() if hasattr(idx, "date") else date.fromisoformat(str(idx)[:10])
        price_t  = float(prices.iloc[t])

        # ── Aportación legacy (antes del step, solo cash, sin compra forzada) ──
        # B3b: el primer día del backtest (t=0) nunca aporta -- ese primer
        # flujo de caja ya es initial_capital, no una aportación periódica
        # adicional. Sin este guard, cuando contrib_start coincide con el
        # primer día de cotización real de la serie (caso por defecto, sin
        # start_date explícito), _is_contribution_date dispara en t=0 y el
        # backtest cuenta una aportación de más el primer día.
        if periodic_contribution is not None and contrib_start is not None and t > 0:
            if _is_contribution_date(
                dt, periodic_contribution.frequency, contrib_start, trading_days_by_month
            ):
                engine.add_contribution(dt, periodic_contribution.amount)

        # Usar last_pred_ret como fallback cuando no llega predicción nueva.
        pred_ret  = last_pred_ret
        pred_prob = last_pred_prob
        if predicted_returns is not None:
            ts = pd.Timestamp(idx)
            if ts in predicted_returns.index:
                pred_ret      = float(predicted_returns.loc[ts])
                last_pred_ret = pred_ret
            elif dt in predicted_returns.index:
                pred_ret      = float(predicted_returns.loc[dt])
                last_pred_ret = pred_ret

        if predicted_probs is not None:
            ts = pd.Timestamp(idx)
            if ts in predicted_probs.index:
                pred_prob      = float(predicted_probs.loc[ts])
                last_pred_prob = pred_prob

        engine.step(
            t=t,
            predicted_return=pred_ret,
            predicted_prob=pred_prob,
            step_date=dt,
        )

        # ── Aportaciones/retiradas con tramos (después del step para
        #    acceder al precio y poder hacer compras/ventas forzadas) ──────
        # B3b: mismo guard que la ruta legacy -- el primer día (t=0) nunca
        # aporta, ese flujo ya es initial_capital.
        if t > 0 and contribution_schedule is not None and contribution_schedule.tranches:
            active = _get_active_tranche(
                contribution_schedule.tranches, dt, schedule_event_count
            )
            if active is not None and active.frequency != "none":
                # Determinar start_date efectiva del tramo activo
                tranche_start: date
                if active.start_date is not None:
                    tranche_start = active.start_date
                elif active.start_contribution_n is not None:
                    # Para start_contribution_n, el tramo arranca desde la primera
                    # fecha del backtest (la condición se evalúa por contador)
                    tranche_start = (
                        prices.index[0].date()
                        if hasattr(prices.index[0], "date")
                        else date.fromisoformat(str(prices.index[0])[:10])
                    )
                else:
                    tranche_start = (
                        prices.index[0].date()
                        if hasattr(prices.index[0], "date")
                        else date.fromisoformat(str(prices.index[0])[:10])
                    )

                if _is_contribution_date(
                    dt, active.frequency, tranche_start, trading_days_by_month
                ):
                    engine.process_contribution_event(dt, active.amount, price_t)
                    schedule_event_count += 1

    return engine.finalize(
        benchmark_prices=benchmark_prices,
        force_liquidation=force_liquidation,
        granularity=granularity,
        tax_regime=tax_regime,
    )


def step_iterator(
    prices: pd.Series,
    strategy: Strategy,
    predicted_returns: Optional[pd.Series] = None,
    predicted_probs:   Optional[pd.Series] = None,
    **engine_kwargs,
) -> Iterator[Tuple[BacktestEngine, StepResult]]:
    """
    Generador para modo paso a paso interactivo.

    Yields (engine, step_result) en cada paso, permitiendo al caller
    inspeccionar o modificar el estado entre pasos.

    Ejemplo:
        for engine, step in step_iterator(prices, strategy, predicted_returns=preds):
            print(f"{step.date}: equity={step.equity:.2f}€  signal={step.signal}")

    Args:
        prices:            Serie de precios.
        strategy:          Estrategia.
        predicted_returns: Retornos predichos (opcional).
        predicted_probs:   Probabilidades predichas (opcional).
        **engine_kwargs:   Argumentos adicionales para BacktestEngine.

    Yields:
        (engine, StepResult)
    """
    engine = BacktestEngine(strategy=strategy, **engine_kwargs)
    engine.reset(prices)

    last_pred_ret:  Optional[float] = None
    last_pred_prob: Optional[float] = None

    for t in range(len(prices)):
        idx = prices.index[t]
        dt  = idx.date() if hasattr(idx, "date") else date.fromisoformat(str(idx)[:10])

        pred_ret  = last_pred_ret
        pred_prob = last_pred_prob
        ts = pd.Timestamp(idx)

        if predicted_returns is not None and ts in predicted_returns.index:
            v = predicted_returns.loc[ts]
            if pd.notna(v):
                pred_ret      = float(v)
                last_pred_ret = pred_ret

        if predicted_probs is not None and ts in predicted_probs.index:
            v = predicted_probs.loc[ts]
            if pd.notna(v):
                pred_prob      = float(v)
                last_pred_prob = pred_prob

        result = engine.step(
            t=t,
            predicted_return=pred_ret,
            predicted_prob=pred_prob,
            step_date=dt,
        )
        yield engine, result
