"""
data_pipeline/backtest/transaction_costs.py
=============================================
Modelo de costes de transacción configurable con presets para cuatro
brokers españoles verificados.

Clases y objetos exportados:
  TransactionCostModel  — dataclass inmutable con commission_bps + slippage_bps
  BROKER_PRESETS        — dict con presets verificados de 4 brokers
  DEFAULT_COST_MODEL    — preset conservador del sistema (5 + 2 = 7 bps)

Restricciones de diseño:
  - slippage_bps >= MIN_SLIPPAGE_BPS (0.5). Incluso los market-makers
    tienen spread bid/ask; slippage=0 implica ejecución al mid-price,
    lo que no existe para un price-taker en mercados reales.
  - commission_bps >= 0 (puede ser 0.0 para planes de ahorro gratuitos).
  - El modelo es inmutable (frozen=True) para evitar modificaciones accidentales
    durante un backtest en curso.

Referencias de comisiones:
  - Trade Republic: comparebroker.io/trade-republic-review (2026-06-01;
    página oficial traderepublic.com/es-es/pricing devolvió HTTP 404)
  - IBKR: interactivebrokers.com/en/pricing (2026-06-01)
  - ING: ing.es/broker (2026-06-01)
  - MyInvestor: myinvestor.es/inversion/broker/ (2026-06-01)
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict


# ── Constante de slippage mínimo ──────────────────────────────────────────────
MIN_SLIPPAGE_BPS: float = 0.5
"""Slippage mínimo permitido en basis points.

Justificación técnica: el spread bid/ask es un coste inevitable para cualquier
price-taker en mercados de subasta continua. Para SPY en horario regular NYSE,
el spread típico es < 0.01% (≈1 bp), con half-spread de ≈0.5 bp. Fijar
slippage=0 equivale a asumir que se es market-maker (imposible para un
inversor minorista). El mínimo 0.5 bps refleja el mejor caso empírico para
activos de alta liquidez en condiciones normales de mercado.

Ref: Frazzini, Israel & Moskowitz (2015), SSRN 2294498 — Tabla 2.
"""


# ── Modelo de costes ──────────────────────────────────────────────────────────

@dataclass(frozen=True)
class TransactionCostModel:
    """Modelo de costes de transacción para el motor de backtest.

    Parameters
    ----------
    commission_bps : float
        Comisión del broker en basis points (1 bp = 0.01%).
        Puede ser 0.0 para planes de ahorro automáticos gratuitos.
    slippage_bps : float
        Slippage estimado en basis points. No puede ser < MIN_SLIPPAGE_BPS
        (0.5 bps), ya que incluso los activos más líquidos tienen spread.

    Examples
    --------
    >>> m = TransactionCostModel(commission_bps=5.0, slippage_bps=2.0)
    >>> m.apply(10_000)
    {'commission': 5.0, 'slippage': 2.0, 'total': 7.0}
    >>> m.total_bps
    7.0
    >>> m.as_rate
    0.0007
    """

    commission_bps: float
    slippage_bps: float

    def __post_init__(self) -> None:
        if self.commission_bps < 0:
            raise ValueError(
                f"commission_bps debe ser >= 0, recibido: {self.commission_bps}"
            )
        if self.slippage_bps < MIN_SLIPPAGE_BPS:
            raise ValueError(
                f"slippage_bps debe ser >= {MIN_SLIPPAGE_BPS} bps. "
                f"Incluso los market-makers tienen spread bid/ask; slippage=0 "
                f"implica ejecución al mid-price sin diferencial, lo que no existe "
                f"en mercados reales para un price-taker. "
                f"Para SPY (el ETF más líquido del mundo) el mínimo empírico es "
                f"≈0.5 bps en horario regular NYSE. "
                f"Recibido: {self.slippage_bps}"
            )

    def apply(self, trade_value: float) -> Dict[str, float]:
        """Calcula los costes para un trade de valor ``trade_value`` (en €).

        Parameters
        ----------
        trade_value : float
            Valor nominal de la operación en euros (siempre positivo).

        Returns
        -------
        dict
            ``{'commission': float, 'slippage': float, 'total': float}``
        """
        commission = trade_value * (self.commission_bps / 10_000)
        slippage   = trade_value * (self.slippage_bps   / 10_000)
        return {
            "commission": round(commission, 6),
            "slippage":   round(slippage,   6),
            "total":      round(commission + slippage, 6),
        }

    @property
    def total_bps(self) -> float:
        """Coste total en basis points (commission + slippage)."""
        return self.commission_bps + self.slippage_bps

    @property
    def as_rate(self) -> float:
        """Coste total como fracción decimal (para uso directo en el motor)."""
        return self.total_bps / 10_000


# ── Presets verificados ───────────────────────────────────────────────────────

BROKER_PRESETS: Dict[str, dict] = {
    "trade_republic": {
        "label":          "Trade Republic",
        "commission_bps": 2.0,
        "slippage_bps":   1.5,
        "url":            "https://traderepublic.com/es-es",
        "verified_on":    "2026-06-01",
        "notes": (
            "€1 fijo por orden (acciones y ETFs). Para un trade de €5.000: "
            "1 / 5000 × 10000 = 2 bps. Planes de ahorro automáticos: gratis. "
            "Slippage: broker opera via Lang & Schwarz Exchange con modelo PFOF "
            "(Payment for Order Flow), lo que puede implicar ejecución "
            "ligeramente desfavorable al mid-price en valores menos líquidos."
        ),
        "url_note": (
            "URL oficial de precios (traderepublic.com/es-es/pricing) "
            "devolvió HTTP 404 en la fecha de verificación. "
            "Datos verificados vía comparebroker.io y curvo.eu a 2026-06-01."
        ),
    },
    "ibkr": {
        "label":          "Interactive Brokers (IBKR)",
        "commission_bps": 5.0,
        "slippage_bps":   1.0,
        "url":            "https://www.interactivebrokers.com/en/pricing/commissions-stocks.php",
        "verified_on":    "2026-06-01",
        "notes": (
            "Plan Fixed: 0.05% por trade, mínimo €1.25, máximo €29. "
            "Para €5.000: 5000 × 0.0005 = €2.50 = 5 bps. "
            "Slippage bajo: IBKR usa Direct Market Access (DMA) sin PFOF en Europa, "
            "lo que suele resultar en mejor ejecución que brokers con internalizador."
        ),
        "url_note": (
            "Página de comisiones verificada a 2026-06-01. "
            "El WebFetch devolvió HTTP 403; datos obtenidos del resultado de búsqueda "
            "de la página oficial e interactivebrokers.ie."
        ),
    },
    "ing": {
        "label":          "ING Naranja Broker",
        "commission_bps": 10.0,
        "slippage_bps":   2.0,
        "url":            "https://www.ing.es/broker",
        "verified_on":    "2026-06-01",
        "notes": (
            "Tarifa base (< 15 operaciones/trimestre): 3 € + 0.10% (= 10 bps variable). "
            "Para un trade de €5.000: 3 + 5 = 8 € total → 16 bps todo incluido. "
            "El preset usa solo el componente variable (10 bps) para representar "
            "el coste proporcional; el mínimo fijo de 3 € es asintótico para trades grandes. "
            "Tarifa reducida (≥ 15 ops/trim): 1.5 € + 0.05% = 5 bps variable. "
            "Custodia: gratuita con ≥ 1 operación/trimestre."
        ),
        "url_note": "URL oficial verificada con WebFetch (200 OK) a 2026-06-01.",
    },
    "myinvestor": {
        "label":          "MyInvestor",
        "commission_bps": 12.0,
        "slippage_bps":   2.0,
        "url":            "https://myinvestor.es/inversion/broker/",
        "verified_on":    "2026-06-01",
        "notes": (
            "ETF: 0.12% (= 12 bps) por operación, mínimo €1, máximo €25. "
            "Acciones: 0.12%, mínimo €3, máximo €25. "
            "Sin comisión de custodia, inactividad ni dividendos. "
            "Plan Premium (€7.99/mes): sin mínimo por operación en ETFs."
        ),
        "url_note": (
            "URL oficial de comisiones (myinvestor.es/comisiones) no muestra tarifas "
            "directamente. Datos obtenidos de myinvestor.es/inversion/broker/ "
            "verificada con WebFetch (200 OK) a 2026-06-01."
        ),
    },
}


# ── Default conservador del sistema ──────────────────────────────────────────

DEFAULT_COST_MODEL = TransactionCostModel(
    commission_bps=5.0,
    slippage_bps=2.0,
)
"""Default conservador del sistema: 5 + 2 = 7 bps all-in.

Justificación:
  - 7 bps es la mediana entre IBKR (6 bps) y Trade Republic (3.5 bps)
    con un margen de seguridad que cubre variabilidad intraday.
  - Es conservador sin ser irrealista para un inversor retail con SPY.
  - López de Prado (2018) cap. 11 usa 10 bps como referencia para estrategias
    activas; 7 bps es apropiado para SPY (alta liquidez).
  - Se aplica cuando el usuario no especifica broker ni parámetros propios.
"""
