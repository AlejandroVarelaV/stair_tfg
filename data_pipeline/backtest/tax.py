"""
data_pipeline/backtest/tax.py

Modelado fiscal español para ganancias patrimoniales:
  - Tres regímenes fiscales: IRPF persona física, IS PYME, IS general.
  - Tramos IRPF 2024 sobre base del ahorro con compensación de pérdidas.
  - Regla anti-lavado fiscal (art. 33.5 LIRPF): si se vende con pérdida y se
    recompra el mismo activo en menos de 2 meses, la pérdida NO es deducible
    hasta que se vende la posición recomprada.

Marco legal:
  - Ley 35/2006 del IRPF, art. 46, 49 y 66.
  - Ley 27/2014 del IS, art. 10, 26 y 29.1.
  - Ley 31/2022 de Presupuestos Generales, art. 34 (tipo reducido PYME 23%).
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from datetime import date
from enum import Enum
from typing import Iterable, List, Optional, Tuple

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Régimen fiscal
# ---------------------------------------------------------------------------

class TaxRegime(Enum):
    """
    Regímenes fiscales españoles aplicables a ganancias patrimoniales
    por transmisión de valores bursátiles.

    IRPF_INDIVIDUAL:
        Persona física residente en España.
        Base del ahorro, tramos progresivos 2024.
        Ref: Ley 35/2006, art. 46 y 66.

    IS_PYME:
        Persona jurídica con cifra de negocio < 1.000.000€.
        Tipo reducido del Impuesto de Sociedades.
        Ref: Ley 27/2014, art. 29.1 + Ley 31/2022, art. 34.

    IS_GENERAL:
        Persona jurídica régimen general.
        Tipo general del Impuesto de Sociedades.
        Ref: Ley 27/2014, art. 29.1.
    """
    IRPF_INDIVIDUAL = "irpf_individual"
    IS_PYME         = "is_pyme"
    IS_GENERAL      = "is_general"


class TaxCalculator:
    """
    Calcula el impuesto español sobre ganancias patrimoniales derivadas
    de la transmisión de valores bursátiles. Soporta tres regímenes:

    1. IRPF_INDIVIDUAL (persona física):
       Tramos progresivos sobre base del ahorro (art. 66 LIRPF):
         0 – 6.000€:          19%
         6.000 – 50.000€:     21%
         50.000 – 200.000€:   23%
         200.000 – 300.000€:  27%
         > 300.000€:          28%
       Compensación de pérdidas intraanual (art. 49 LIRPF): las minusvalías
       del ejercicio reducen las plusvalías antes de aplicar los tramos.

    2. IS_PYME (persona jurídica, cifra negocio < 1M€):
       Tipo fijo 23% sobre resultado neto.
       Ref: Ley 27/2014, art. 29.1 + Ley 31/2022, art. 34.

    3. IS_GENERAL (persona jurídica, régimen general):
       Tipo fijo 25% sobre resultado neto.
       Ref: Ley 27/2014, art. 29.1.
       Las pérdidas compensan sin límite temporal (art. 26 LIS).

    En todos los regímenes la regla anti-lavado (art. 33.5 LIRPF) se aplica
    al rastrear cuándo se materializa la pérdida.

    Args:
        regime: régimen fiscal a aplicar. Default: TaxRegime.IRPF_INDIVIDUAL.
    """

    IRPF_BRACKETS: List[Tuple[float, float]] = [
        (6_000.0,      0.19),
        (50_000.0,     0.21),
        (200_000.0,    0.23),
        (300_000.0,    0.27),
        (float("inf"), 0.28),
    ]
    IS_PYME_RATE:    float = 0.23
    IS_GENERAL_RATE: float = 0.25

    _BRACKET_LABELS = ["0-6000€", "6000-50000€", "50000-200000€", "200000-300000€", ">300000€"]

    def __init__(self, regime: TaxRegime = TaxRegime.IRPF_INDIVIDUAL) -> None:
        self.regime = regime

    def _irpf_breakdown(self, net_gain: float) -> Tuple[float, List[dict]]:
        """Devuelve (tax_total, breakdown_list) para IRPF con tramos."""
        tax = 0.0
        breakdown: List[dict] = []
        prev = 0.0
        for idx, (upper, rate) in enumerate(self.IRPF_BRACKETS):
            slice_top = min(net_gain, upper)
            base = slice_top - prev
            if base <= 0:
                break
            t = round(base * rate, 2)
            tax += t
            label = self._BRACKET_LABELS[idx] if idx < len(self._BRACKET_LABELS) else f">{prev:.0f}€"
            breakdown.append({"bracket": label, "rate": rate,
                               "base": round(base, 2), "tax": t})
            prev = upper
            if net_gain <= upper:
                break
        return round(tax, 2), breakdown

    def compute_tax_due(
        self,
        realized_gains:  List[float],
        realized_losses: List[float],
    ) -> dict:
        """
        Calcula el impuesto sobre el resultado neto del ejercicio.

        Para IRPF_INDIVIDUAL:
          1. net = sum(gains) + sum(losses)  [losses son negativos]
          2. Si net <= 0: tax_due = 0 (pérdida neta — sin impuesto)
          3. Si net > 0: aplicar tramos progresivos sobre net.
          Ref: art. 49 LIRPF — compensación de rendimientos negativos.

        Para IS_PYME e IS_GENERAL:
          1. net = sum(gains) + sum(losses)
          2. Si net <= 0: tax_due = 0
          3. Si net > 0: tax_due = net × tipo_fijo
          Ref: art. 10 y 26 LIS — compensación sin límite temporal.

        Args:
            realized_gains:  lista de plusvalías realizadas (> 0).
            realized_losses: lista de minusvalías realizadas (< 0 o 0).

        Returns:
            {
              "regime": str,
              "gross_gain":     float,   # suma de plusvalías
              "gross_loss":     float,   # suma de minusvalías (≤ 0)
              "net_gain":       float,   # base imponible
              "tax_due":        float,   # impuesto a pagar
              "effective_rate": float,   # tipo efectivo sobre net_gain
              "net_after_tax":  float,   # net_gain − tax_due
              "breakdown":      list | None,  # tramos (IRPF) o None (IS)
            }
        """
        gross_gain = float(sum(realized_gains)) if realized_gains else 0.0
        gross_loss = float(sum(realized_losses)) if realized_losses else 0.0
        net_gain   = gross_gain + gross_loss

        breakdown: Optional[List[dict]] = None

        if net_gain <= 0.0:
            tax_due        = 0.0
            effective_rate = 0.0
        elif self.regime == TaxRegime.IRPF_INDIVIDUAL:
            tax_due, breakdown = self._irpf_breakdown(net_gain)
            effective_rate = round(tax_due / net_gain, 4) if net_gain > 0 else 0.0
        elif self.regime == TaxRegime.IS_PYME:
            tax_due        = round(net_gain * self.IS_PYME_RATE, 2)
            effective_rate = self.IS_PYME_RATE
        elif self.regime == TaxRegime.IS_GENERAL:
            tax_due        = round(net_gain * self.IS_GENERAL_RATE, 2)
            effective_rate = self.IS_GENERAL_RATE
        else:
            tax_due        = 0.0
            effective_rate = 0.0

        return {
            "regime":        self.regime.value,
            "gross_gain":    round(gross_gain, 2),
            "gross_loss":    round(gross_loss, 2),
            "net_gain":      round(net_gain, 2),
            "tax_due":       tax_due,
            "effective_rate": effective_rate,
            "net_after_tax": round(net_gain - tax_due, 2),
            "breakdown":     breakdown,
        }


# ---------------------------------------------------------------------------
# Tramos IRPF 2024 — ganancias patrimoniales (base del ahorro)
# ---------------------------------------------------------------------------
# (límite_superior_€, tipo_marginal)
# El último tramo no tiene límite superior → float('inf')
IRPF_BRACKETS: List[Tuple[float, float]] = [
    (6_000.0,      0.19),
    (50_000.0,     0.21),
    (200_000.0,    0.23),
    (300_000.0,    0.27),
    (float("inf"), 0.28),
]

WASH_SALE_DAYS = 61  # < 2 meses naturales → 61 días cubre todos los meses


def compute_irpf(net_gain: float) -> float:
    """
    Calcula el impuesto IRPF sobre la ganancia neta total según los tramos
    de la base del ahorro vigentes en 2024.

    Args:
        net_gain: Ganancia patrimonial neta en euros. Si es <= 0, no hay impuesto.

    Returns:
        Impuesto a pagar en euros (>= 0).

    References:
        Ley 35/2006, de 28 de noviembre, del IRPF, art. 66 (base liquidable
        del ahorro). Tramos actualizados por Ley de Presupuestos Generales
        del Estado 2023.
    """
    if net_gain <= 0.0:
        return 0.0

    tax = 0.0
    prev_limit = 0.0
    for upper, rate in IRPF_BRACKETS:
        slice_top = min(net_gain, upper)
        taxable_slice = slice_top - prev_limit
        if taxable_slice <= 0:
            break
        tax += taxable_slice * rate
        prev_limit = upper
        if net_gain <= upper:
            break

    logger.debug("IRPF sobre %.2f€ de ganancia neta: %.2f€", net_gain, tax)
    return round(tax, 2)


def effective_tax_rate(net_gain: float) -> float:
    """Tipo efectivo (0.0 – 1.0) sobre la ganancia neta."""
    if net_gain <= 0.0:
        return 0.0
    return compute_irpf(net_gain) / net_gain


# ---------------------------------------------------------------------------
# Registro de operaciones para la regla anti-lavado fiscal
# ---------------------------------------------------------------------------

@dataclass
class TaxLot:
    """
    Representa un lote de compra para seguimiento fiscal (FIFO).

    Attributes:
        buy_date:       Fecha de compra.
        shares:         Número de participaciones en este lote.
        cost_per_share: Precio de coste unitario (ya incluye comisión de compra).
        deferred_loss:  Pérdida diferida adscrita a este lote (regla anti-lavado,
                        modo legado -- ver WashSaleTracker). Se asigna desde
                        total_deferred_loss en open_lot() y se libera
                        proporcionalmente en close_lots_fifo().
        lot_id:         Identificador único y estable del lote (asignado por
                        WashSaleTracker.open_lot(), nunca reutilizado). B5b:
                        permite excluir "el lote que se vende" al comprobar si
                        hubo una recompra genuina -- sin esto, la única compra
                        de una operación LONG-flat-LONG de ida y vuelta se
                        contaba a sí misma como "recompra reciente" de su
                        propia venta (bug del hueco de 28.046,15€, ver
                        check_wash_sale()).
    """
    buy_date: date
    shares: float
    cost_per_share: float
    deferred_loss: float = 0.0
    lot_id: int = -1


@dataclass
class WashSaleTracker:
    """
    Rastreador de la regla anti-lavado fiscal española (art. 33.5 LIRPF):
    Si se vende con pérdida y se recompra el mismo activo en < 2 meses,
    la pérdida no es computable hasta la venta del lote recomprado.

    SOLO PARA POSICIONES LARGAS (B5d): este tracker (open_lot/
    close_lots_fifo/check_wash_sale) nunca se invoca para el P&L de
    posiciones CORTAS -- BacktestEngine calcula el resultado de un corto
    directamente ((precio_entrada - precio_salida) × acciones - coste) sin
    pasar por WashSaleTracker en ningún punto. Es una limitación de
    modelado deliberada, no un bug: la regla anti-lavado del art. 33.5
    LIRPF está pensada para "recompra de valores homogéneos" tras una
    venta con pérdida de una posición LARGA (poseída en cartera); aplicar
    la misma mecánica de lotes FIFO a una posición corta (que nunca
    "posee" el activo, sino que lo toma prestado) exigiría un modelo de
    lotes de préstamo/cobertura distinto que este motor no implementa.
    Documentado explícitamente aquí para que quede claro en el código, no
    solo en la evidencia del diagnóstico.

    Dos modos de determinación en check_wash_sale(), ambos alimentan el
    mismo total_deferred_loss / expire_pending_losses():

      MODO LEGADO (excluded_lot_ids=None, parámetro last_buy_date):
      compara la venta contra una única fecha de última compra que pasa el
      caller, mirando solo hacia ATRÁS. Se mantiene tal cual para no
      romper los tests unitarios existentes que ejercitan WashSaleTracker
      de forma aislada (sin BacktestEngine).

      MODO COMPLETO (excluded_lot_ids=<lotes vendidos en esta operación>):
      usado por BacktestEngine desde B5b/B5c -- consulta purchase_log (el
      registro COMPLETO de compras del backtest, incluidas las forzadas
      por aportaciones, nunca podado) y considera recompra genuina
      cualquier compra en los WASH_SALE_DAYS anteriores O posteriores a la
      venta, EXCLUYENDO explícitamente los lotes que se están vendiendo en
      esta misma operación (que no son una "recompra": son la propia
      posición que se liquida). BacktestEngine ejecuta este modo en
      finalize(), después de recorrer todo el histórico -- no al vender
      cada día -- porque el cálculo fiscal es una liquidación a posteriori
      sobre el registro completo de operaciones (no una decisión de
      trading): mirar compras futuras respecto a la venta está permitido
      aquí y es necesario para detectar la dirección "venta con pérdida,
      recompra posterior" sin la cual el hueco de 28.046,15€ nunca se
      habría cerrado (ver AUDITORIA_B5.md / diagnóstico item 4a).

    Flujo de datos de la pérdida diferida (idéntico en ambos modos):
      1. check_wash_sale()       → detecta el caso y acumula en total_deferred_loss.
      2. open_lot()              → absorbe total_deferred_loss en lot.deferred_loss
                                   del nuevo lote. [FIX B3: conexión que faltaba]
      3. close_lots_fifo()       → libera lot.deferred_loss al vender el lote.
      4. expire_pending_losses() → confirma como computable cualquier pérdida en
                                   total_deferred_loss sin lote asociado. [FIX B2,
                                   B5c: ahora SÍ se invoca desde BacktestEngine.finalize()]

    La implementación sigue el enfoque FIFO para los lotes de compra.
    """

    lots: List[TaxLot] = field(default_factory=list)
    # Pérdidas diferidas en tránsito: generadas por check_wash_sale() y
    # pendientes de adscribirse al próximo lote que se abra con open_lot().
    total_deferred_loss: float = 0.0
    # B5b: registro COMPLETO de compras (lot_id, buy_date) -- a diferencia
    # de `lots`, nunca se poda al vender: check_wash_sale() en modo
    # completo lo necesita entero para poder mirar compras muy anteriores
    # a un lote ya cerrado hace tiempo.
    purchase_log: List[Tuple[int, date]] = field(default_factory=list)
    _next_lot_id: int = 0

    def open_lot(self, buy_date: date, shares: float, cost_per_share: float,
                 deferred_loss: float = 0.0) -> None:
        """
        Registra una compra como nuevo lote fiscal.

        FIX B3 — antes de este fix, check_wash_sale() acumulaba la pérdida
        en total_deferred_loss pero open_lot() creaba el lote siempre con
        lot.deferred_loss=0.0. Como close_lots_fifo() lee lot.deferred_loss
        (no total_deferred_loss), la pérdida flotaba en el tracker sin liberarse
        nunca al vender el lote recomprado.

        La corrección: si hay pérdida pendiente en total_deferred_loss y el
        caller no pasa un deferred_loss explícito, se adscribe al nuevo lote.
        """
        if deferred_loss == 0.0 and self.total_deferred_loss > 0.0:
            deferred_loss = self.total_deferred_loss
            self.total_deferred_loss = 0.0
            logger.debug(
                "open_lot: adscriendo %.2f€ de pérdida diferida pendiente "
                "al lote %s.", deferred_loss, buy_date,
            )

        lot_id = self._next_lot_id
        self._next_lot_id += 1

        lot = TaxLot(
            buy_date=buy_date,
            shares=shares,
            cost_per_share=cost_per_share,
            deferred_loss=deferred_loss,
            lot_id=lot_id,
        )
        self.lots.append(lot)
        # B5b: purchase_log nunca se poda -- es el registro completo que
        # check_wash_sale(excluded_lot_ids=...) necesita para el modo
        # completo (ver docstring de la clase).
        self.purchase_log.append((lot_id, buy_date))
        logger.debug(
            "Lote abierto: %s  %.4f acc × %.4f€  (pérdida diferida=%.2f€, lot_id=%d)",
            buy_date, shares, cost_per_share, deferred_loss, lot_id,
        )

    def close_lots_fifo(
        self,
        sell_date: date,
        shares_to_sell: float,
        sell_price_per_share: float,
    ) -> Tuple[float, float, List[int]]:
        """
        Cierra lotes en orden FIFO y calcula ganancia/pérdida neta real.

        La pérdida diferida adscrita a cada lote (lot.deferred_loss) se libera
        proporcionalmente al vender. Esta liberación reduce la ganancia neta
        efectiva del período, reflejando que la pérdida original —diferida por
        la regla anti-lavado— ahora sí es fiscalmente computable.

        Returns:
            (realized_gain, deferred_loss_released, consumed_lot_ids)
            - realized_gain:           ganancia o pérdida bruta de esta venta.
            - deferred_loss_released:  pérdidas diferidas de lotes anteriores
                                       que se liberan al vender este lote.
            - consumed_lot_ids:        lot_id de TODOS los lotes de los que se
                                       vendió algo en esta llamada (íntegra o
                                       parcialmente). B5b: check_wash_sale()
                                       en modo completo los necesita para
                                       excluir "el lote que se vende" de la
                                       comprobación de recompra -- antes se
                                       pasaba un valor fijo (0.0) sin uso.
        """
        remaining = shares_to_sell
        realized_gain = 0.0
        deferred_released = 0.0
        consumed_lot_ids: List[int] = []

        consumed_idx: List[int] = []
        for i, lot in enumerate(self.lots):
            if remaining <= 0:
                break
            sold_from_lot = min(lot.shares, remaining)
            if sold_from_lot <= 0:
                continue
            consumed_lot_ids.append(lot.lot_id)
            gain = sold_from_lot * (sell_price_per_share - lot.cost_per_share)
            realized_gain += gain
            # Liberar pérdida diferida proporcional de este lote
            if lot.shares > 0:
                proportion = sold_from_lot / lot.shares
                deferred_released += lot.deferred_loss * proportion
                lot.deferred_loss -= lot.deferred_loss * proportion
            lot.shares -= sold_from_lot
            remaining -= sold_from_lot
            if lot.shares < 1e-9:
                consumed_idx.append(i)

        # Eliminar lotes consumidos (en orden inverso para no desplazar índices)
        for i in reversed(consumed_idx):
            self.lots.pop(i)

        self.total_deferred_loss -= deferred_released
        return realized_gain, deferred_released, consumed_lot_ids

    def check_wash_sale(
        self,
        sell_date: date,
        sell_loss: float,
        last_buy_date: Optional[date] = None,
        excluded_lot_ids: Optional[Iterable[int]] = None,
    ) -> Tuple[float, float]:
        """
        Determina si una pérdida realizada debe diferirse por la regla
        anti-lavado (recompra de valores homogéneos en los 2 meses
        anteriores O posteriores a la venta -- art. 33.5 LIRPF).

        Dos modos (ver docstring de la clase para el porqué de cada uno):

        MODO COMPLETO (excluded_lot_ids no es None) -- el que usa
        BacktestEngine desde B5b: busca en `purchase_log` (el registro
        COMPLETO de compras, nunca podado) cualquier compra, EXCLUYENDO
        los lotes en `excluded_lot_ids` (los que se están vendiendo en
        ESTA misma operación -- no cuentan como "recompra" de sí mismos,
        ver TaxLot.lot_id), dentro de ±WASH_SALE_DAYS días de sell_date.
        Mira en ambas direcciones porque este modo se invoca desde
        finalize(), con el registro completo del backtest ya conocido --
        es contabilidad fiscal a posteriori, no una decisión de trading.

        MODO LEGADO (excluded_lot_ids es None, comportamiton preexistente,
        sin cambios) -- compara sell_date contra el único `last_buy_date`
        que pasa el caller, mirando SOLO hacia atrás
        (0 <= sell_date - last_buy_date < WASH_SALE_DAYS). Si
        last_buy_date is None, la regla no puede activarse -- no hay
        "lavado" sin compra previa conocida -- y la pérdida es
        inmediatamente computable.

        En ambos modos, si se difiere, deposita la pérdida en
        total_deferred_loss -- la siguiente llamada a open_lot() la
        adscribirá al nuevo lote, desde donde close_lots_fifo() la
        liberará al vender, o expire_pending_losses() la confirmará como
        computable al cierre del backtest si ningún lote la absorbe.

        Args:
            sell_date:        Fecha de venta.
            sell_loss:        Pérdida realizada (valor negativo).
            last_buy_date:     Modo legado -- fecha de la última compra.
            excluded_lot_ids: Modo completo -- lot_id de los lotes que se
                              venden en esta operación (ver
                              close_lots_fifo()).

        Returns:
            (computable_loss, deferred_loss): ambos >= 0 en valor absoluto.
            computable_loss + deferred_loss == abs(sell_loss)
        """
        if sell_loss >= 0:
            return 0.0, 0.0

        abs_loss = abs(sell_loss)

        if excluded_lot_ids is not None:
            excluded = set(excluded_lot_ids)
            has_repurchase = any(
                lot_id not in excluded
                and abs((buy_date - sell_date).days) <= WASH_SALE_DAYS
                for lot_id, buy_date in self.purchase_log
            )
            if has_repurchase:
                logger.warning(
                    "Regla anti-lavado activada (modo completo): venta %s "
                    "con pérdida %.2f€ -- recompra genuina en ±%d días. "
                    "Pérdida DIFERIDA.",
                    sell_date, abs_loss, WASH_SALE_DAYS,
                )
                self.total_deferred_loss += abs_loss
                return 0.0, abs_loss
            return abs_loss, 0.0

        # ── Modo legado (sin cambios de comportamiento) ────────────────────
        if last_buy_date is None:
            return 0.0, 0.0  # Sin compra previa: nada que diferir

        days_since_buy = (sell_date - last_buy_date).days
        if 0 <= days_since_buy < WASH_SALE_DAYS:
            logger.warning(
                "Regla anti-lavado activada: venta %s con pérdida %.2f€ "
                "— última compra hace %d días (< %d). Pérdida DIFERIDA.",
                sell_date, abs_loss, days_since_buy, WASH_SALE_DAYS,
            )
            self.total_deferred_loss += abs_loss
            return 0.0, abs_loss
        return abs_loss, 0.0

    def expire_pending_losses(self, as_of_date: date) -> float:
        """
        FIX B2 — confirma como computables fiscalmente las pérdidas que están
        en total_deferred_loss sin haber sido absorbidas por ningún lote nuevo.

        Cuándo ocurre esto:
          - Se vendió con pérdida y se activó la regla anti-lavado (hubo compra
            previa reciente), pero no hubo recompra posterior dentro de los 61
            días siguientes a la venta. La pérdida es computable.
          - El backtest termina con pérdidas diferidas y ningún lote abierto
            que las absorba: deben liberarse para el cómputo fiscal final.

        Cuándo NO ocurre:
          - Si last_buy_date=None en check_wash_sale, la regla no se activa y
            total_deferred_loss permanece a 0. expire_pending_losses devolverá
            0 en ese caso, que es el comportamiento correcto: no hay nada que
            expirar porque nunca se difirió nada.

        Args:
            as_of_date: Fecha en la que se evalúa la expiración (para logging).

        Returns:
            Importe de pérdidas confirmadas como computables (>= 0.0).
        """
        confirmed = self.total_deferred_loss
        if confirmed > 0.0:
            logger.info(
                "expire_pending_losses (%s): %.2f€ de pérdidas diferidas "
                "sin lote asociado confirmadas como computables.",
                as_of_date, confirmed,
            )
            self.total_deferred_loss = 0.0
        return confirmed


def compute_tax_summary(
    realized_gains: List[float],
    deferred_losses_released: List[float],
) -> dict:
    """
    Calcula el resumen fiscal al final del backtest.

    Args:
        realized_gains:            Lista de ganancias/pérdidas realizadas (€).
        deferred_losses_released:  Pérdidas diferidas liberadas en cada paso.

    Returns:
        Diccionario con:
          gross_gain_eur, net_gain_before_tax, tax_due_eur,
          net_gain_after_tax, effective_tax_rate.
    """
    gross = sum(realized_gains)
    released = sum(deferred_losses_released)
    net_before_tax = gross + released
    tax = compute_irpf(net_before_tax)
    net_after_tax = net_before_tax - tax

    return {
        "gross_gain_eur":       round(gross, 2),
        "net_gain_before_tax":  round(net_before_tax, 2),
        "tax_due_eur":          round(tax, 2),
        "net_gain_after_tax":   round(net_after_tax, 2),
        "effective_tax_rate":   round(effective_tax_rate(net_before_tax), 4),
    }
