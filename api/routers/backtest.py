"""
api/routers/backtest.py
========================
Endpoint del simulador de backtest.

ENDPOINT:
  POST /api/v1/backtest/run

MOTOR DE BACKTEST:
  BacktestEngine del módulo data_pipeline.backtest para las 3 estrategias:
    - buy_and_hold:    BuyAndHoldStrategy
    - mean_reversion:  MeanReversionStrategy (filtros momentum/MA/modelo combinables)
    - model_signal:    ModelSignalStrategy (requiere model_name)

MÉTRICAS:
  Calculadas por compute_all_metrics() del motor real.
  Sharpe, Max Drawdown, Calmar, retorno total/anualizado.
"""

from __future__ import annotations

import logging
import os
from datetime import date
from math import isnan
from typing import List, Optional, Tuple

import pandas as pd
from fastapi import APIRouter, HTTPException
from sqlalchemy import create_engine
from sqlalchemy.engine import Engine

from api.schemas import (
    BacktestEquityPoint,
    BacktestMetrics,
    BacktestRequest,
    BacktestResponse,
)

logger = logging.getLogger(__name__)

router = APIRouter(tags=["Backtest"])

DB_URL    = os.getenv("DATABASE_URL", "postgresql://user:pass@localhost:5432/sp500")
MODEL_DIR = os.getenv("MODEL_DIR", "models/")

_engine: Engine = create_engine(DB_URL, pool_pre_ping=True)


# =========================================================================== #
# Helpers fiscales                                                              #
# =========================================================================== #

_TAX_REGIME_MAP = {
    "irpf_individual": "IRPF_INDIVIDUAL",
    "is_pyme":         "IS_PYME",
    "is_general":      "IS_GENERAL",
}


def _apply_tax(net_gain: float, tax_regime_str: str) -> dict:
    """Aplica TaxCalculator al beneficio neto del backtest."""
    from data_pipeline.backtest.tax import TaxCalculator, TaxRegime  # noqa: PLC0415
    regime_map = {
        "irpf_individual": TaxRegime.IRPF_INDIVIDUAL,
        "is_pyme":         TaxRegime.IS_PYME,
        "is_general":      TaxRegime.IS_GENERAL,
    }
    regime = regime_map.get(tax_regime_str, TaxRegime.IRPF_INDIVIDUAL)
    calc   = TaxCalculator(regime)
    gains  = [net_gain] if net_gain > 0 else []
    losses = [net_gain] if net_gain < 0 else []
    return calc.compute_tax_due(gains, losses)


# =========================================================================== #
# Helpers para el motor real (BacktestEngine)                                  #
# =========================================================================== #


def _compute_win_rate(steps) -> float:
    """Fraction of completed round-trips with positive equity change."""
    wins = closes = 0
    prev_pos, entry_eq = 0, None
    for s in steps:
        if s.position != prev_pos:
            if prev_pos != 0:
                if entry_eq is not None:
                    wins += int(s.equity > entry_eq)
                    closes += 1
            if s.position != 0:
                entry_eq = s.equity
            else:
                entry_eq = None
        prev_pos = s.position
    return wins / closes if closes > 0 else 0.0


def _safe_float(v, default: float = 0.0) -> float:
    """Convierte a float Python nativo, reemplazando NaN/None por default."""
    if v is None:
        return default
    f = float(v)
    return default if isnan(f) else f


def _load_prices(ticker: str, start: date, end: date) -> pd.Series:
    """
    Carga precios de cierre ajustados desde market_features.
    Devuelve pd.Series con DatetimeIndex y nombre = ticker.
    """
    try:
        df = pd.read_sql(
            """
            SELECT date, adj_close
            FROM public.market_features
            WHERE ticker = %(ticker)s
              AND date BETWEEN %(start)s AND %(end)s
            ORDER BY date ASC
            """,
            con=_engine,
            params={
                "ticker": ticker,
                "start":  start.isoformat(),
                "end":    end.isoformat(),
            },
            parse_dates=["date"],
        )
    except Exception as exc:
        logger.error("Error cargando precios para %s: %s", ticker, exc, exc_info=True)
        raise HTTPException(status_code=500, detail=f"Error de base de datos: {exc}")

    if df.empty:
        raise HTTPException(
            status_code=404,
            detail=f"No hay datos para ticker='{ticker}' entre {start} y {end}.",
        )

    return pd.Series(
        df["adj_close"].values.astype(float),
        index=pd.DatetimeIndex(df["date"]),
        name=ticker,
    )


def _build_strategy(req: BacktestRequest):
    """Instancia la estrategia correcta según strategy_name."""
    from data_pipeline.backtest.strategies import (  # noqa: PLC0415
        BuyAndHoldStrategy,
        MeanReversionStrategy,
        ModelSignalStrategy,
    )

    name = req.strategy_name or "buy_and_hold"

    if name == "buy_and_hold":
        return BuyAndHoldStrategy()

    if name == "mean_reversion":
        return MeanReversionStrategy(
            use_momentum_filter=req.use_momentum_filter,
            momentum_lookback=req.momentum_lookback,
            use_ma_filter=req.use_ma_filter,
            ma_window=req.ma_window,
            use_model_filter=req.use_model_filter,
            model_buy_threshold=req.model_buy_threshold,
            allow_short=req.allow_short,
        )

    if name == "model_signal":
        return ModelSignalStrategy(
            buy_threshold=req.buy_threshold,
            sell_threshold=req.sell_threshold,
            allow_short=req.allow_short,
        )

    raise HTTPException(
        status_code=422,
        detail=f"strategy_name='{name}' no reconocido.",
    )


def _load_model_predictions(
    db_url: str,
    ticker: str,
    model_name: str,
    horizon: int,
    granularity: str,
    start: date,
    end: date,
) -> pd.Series:
    """
    Genera predicciones OOS usando el modelo ML especificado.
    Devuelve pd.Series(predicted_return, index=DatetimeIndex).
    """
    from data_pipeline.ml.ml_contract import _reconstruct_inference_X  # noqa: PLC0415
    from data_pipeline.ml.serialization import get_best_model           # noqa: PLC0415

    try:
        model, metadata = get_best_model(
            ticker=ticker,
            granularity=granularity,
            horizon=horizon,
            model_name=model_name,
            model_dir=MODEL_DIR,
        )
    except (FileNotFoundError, ValueError) as exc:
        raise HTTPException(status_code=404, detail=str(exc))

    try:
        X, y, dates = _reconstruct_inference_X(
            db_url=db_url,
            ticker=ticker,
            granularity=granularity,
            horizon=horizon,
            feature_cols=metadata.feature_cols,
            nan_passthrough_cols=metadata.nan_passthrough_cols,
            imputation_mechanism=metadata.imputation_mechanism,
            imputation_constants=metadata.imputation_constants,
        )
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Error al cargar features: {exc}")

    mask = (dates >= pd.Timestamp(start)) & (dates <= pd.Timestamp(end))
    if not mask.any():
        raise HTTPException(
            status_code=404,
            detail=f"Sin datos de features para {ticker} entre {start} y {end}.",
        )

    X_filtered    = X.loc[mask]
    dates_filtered = dates[mask]

    preds = model.predict(X_filtered)
    return pd.Series(preds.astype(float), index=dates_filtered, name="predicted_return")


def _build_contribution(req: BacktestRequest):
    """Crea PeriodicContribution (legacy) si el request lo especifica."""
    if req.periodic_contribution_amount and req.periodic_contribution_frequency:
        from data_pipeline.backtest.backtest_engine import PeriodicContribution  # noqa: PLC0415
        return PeriodicContribution(
            amount=req.periodic_contribution_amount,
            frequency=req.periodic_contribution_frequency,
        )
    return None


def _build_contribution_schedule(req: BacktestRequest):
    """
    Convierte PeriodicContributions (nuevo sistema de tramos) al objeto
    PeriodicContributionSchedule del motor. Devuelve None si no hay tramos.
    """
    if req.periodic_contributions is None or not req.periodic_contributions.tranches:
        return None

    from datetime import date as _date  # noqa: PLC0415
    from data_pipeline.backtest.backtest_engine import (  # noqa: PLC0415
        ContributionTranche as _EngineTranche,
        PeriodicContributionSchedule,
    )

    engine_tranches = []
    for t in req.periodic_contributions.tranches:
        start_date = None
        if t.start_date:
            try:
                start_date = _date.fromisoformat(t.start_date)
            except ValueError:
                logger.warning("start_date inválida ignorada: %s", t.start_date)
        engine_tranches.append(
            _EngineTranche(
                amount=t.amount,
                frequency=t.frequency,
                start_date=start_date,
                start_contribution_n=t.start_contribution_n,
            )
        )
    return PeriodicContributionSchedule(tranches=engine_tranches)


def _serialize_result(
    result,
    req: BacktestRequest,
    benchmark_equity: Optional[pd.Series] = None,
    costs_breakdown: Optional[dict] = None,
) -> BacktestResponse:
    """
    Convierte BacktestResult → BacktestResponse serializable por FastAPI.
    Maneja pd.Series (equity_curve), numpy types y NaN.

    Args:
        result:           BacktestResult del motor principal.
        req:              Request original (para defaults y metadatos).
        benchmark_equity: Curva de equity del benchmark B&H (con mismas
                          aportaciones). Si None, benchmark_value = portfolio_value.
    """
    m  = result.metrics
    ts = result.tax_summary

    # ── Lookup benchmark por fecha ────────────────────────────────────────────
    bm_by_date: dict = {}
    if benchmark_equity is not None:
        for d, v in zip(benchmark_equity.index, benchmark_equity.values):
            bm_by_date[d] = float(v)

    # ── Curva de equity ──────────────────────────────────────────────────────
    equity_curve: List[BacktestEquityPoint] = []
    _last_bm: Optional[float] = None
    for step in result.steps:
        eq  = _safe_float(step.equity)
        raw = bm_by_date.get(step.date)
        if raw is not None:
            _last_bm = raw
        bm_val = _last_bm if _last_bm is not None else eq  # forward-fill; fallback equity
        equity_curve.append(
            BacktestEquityPoint(
                date=step.date,
                portfolio_value=round(eq, 2),
                benchmark_value=round(bm_val, 2),
                signal=int(step.signal),
                equity=round(eq, 2),
            )
        )

    # ── Retorno y alpha del benchmark ─────────────────────────────────────────
    if benchmark_equity is not None and len(benchmark_equity) >= 2:
        bm_first  = _safe_float(benchmark_equity.iloc[0])
        bm_last   = _safe_float(benchmark_equity.iloc[-1])
        bm_return = float(bm_last / bm_first - 1) if bm_first > 0 else 0.0
    else:
        bm_return = _safe_float(m.get("benchmark_total_return_pct", 0.0)) / 100.0

    strategy_total_return = _safe_float(m.get("total_return_pct", 0.0)) / 100.0

    # ── Métricas ─────────────────────────────────────────────────────────────
    metrics = BacktestMetrics(
        total_return=strategy_total_return,
        annualized_return=_safe_float(m.get("annualized_return_pct", 0.0)) / 100.0,
        sharpe_ratio=_safe_float(m.get("sharpe_ratio", 0.0)),
        max_drawdown=_safe_float(-m.get("max_drawdown_pct", 0.0)) / 100.0,
        win_rate=_compute_win_rate(result.steps),
        n_trades=int(result.n_trades),
        final_capital=_safe_float(m.get("final_equity_eur", req.initial_capital)),
        benchmark_return=bm_return,
        alpha=round(strategy_total_return - bm_return, 6),
    )

    # ── Desglose fiscal ───────────────────────────────────────────────────────
    # tax_breakdown es lista de dicts con claves: bracket, rate, base, tax
    # Todos son tipos Python nativos — no requieren conversión adicional.
    tax_breakdown = ts.get("tax_breakdown")

    return BacktestResponse(
        ticker=result.ticker,
        model_name=req.model_name or result.strategy_name,
        strategy_name=result.strategy_name,
        granularity=req.granularity,
        horizon=req.horizon,
        start_date=result.period_start,
        end_date=result.period_end,
        metrics=metrics,
        equity_curve=equity_curve,
        n_points=len(equity_curve),
        n_trades=int(result.n_trades),
        tax_regime=req.tax_regime,
        gross_gain_eur=_safe_float(ts.get("gross_gain_eur", 0.0)),
        gross_loss_eur=_safe_float(ts.get("gross_loss_eur", 0.0)),
        net_gain_before_tax=_safe_float(ts.get("net_gain_before_tax", 0.0)),
        tax_due_eur=_safe_float(ts.get("tax_due_eur", 0.0)),
        effective_tax_rate=_safe_float(ts.get("effective_tax_rate", 0.0)),
        net_gain_after_tax=_safe_float(ts.get("net_gain_after_tax", 0.0)),
        tax_breakdown=tax_breakdown,
        total_contributed_eur=_safe_float(result.total_contributed),
        n_contributions=int(result.n_contributions),
        ttwrr=_safe_float(result.ttwrr) if result.n_contributions > 0 else None,
        total_withdrawn_eur=_safe_float(result.total_withdrawn),
        tax_impact_from_withdrawals_eur=_safe_float(result.tax_impact_from_withdrawals),
        contribution_events=result.contribution_events if result.contribution_events else None,
        # TWR y MWR: solo cuando hubo flujos externos (sin flujos son idénticos
        # al retorno total / CAGR, por lo que no añaden información nueva).
        twr=_safe_float(result.twr) if result.contribution_events else None,
        mwr=_safe_float(result.mwr) if result.contribution_events else None,
        costs_breakdown=costs_breakdown,
    )


# =========================================================================== #
# POST /run                                                                     #
# =========================================================================== #


@router.post(
    "/run",
    response_model=BacktestResponse,
    summary="Ejecutar backtest histórico",
    description=(
        "Simula una estrategia de trading sobre un período histórico usando el motor "
        "BacktestEngine completo. Soporta tres estrategias (buy_and_hold, mean_reversion, "
        "model_signal), tres métodos de sizing y tres regímenes fiscales españoles."
    ),
    responses={
        404: {"description": "Ticker o modelo no encontrado."},
        422: {"description": "Parámetros inválidos."},
    },
)
def run_backtest(request: BacktestRequest) -> BacktestResponse:
    """
    Ejecuta el backtest completo para el período [start_date, end_date].

    Estrategias:
      - buy_and_hold:    compra t=0, mantiene hasta el final.
      - mean_reversion:  señal por momentum inverso / media móvil / modelo.
      - model_signal:    señal del modelo ML con umbrales de confianza.
    """
    from data_pipeline.backtest.backtest_engine import run_backtest as _engine  # noqa: PLC0415
    from data_pipeline.backtest.sizing import SizingMethod                       # noqa: PLC0415
    from data_pipeline.backtest.tax import TaxRegime                             # noqa: PLC0415

    if request.initial_capital <= 0:
        raise HTTPException(
            status_code=422,
            detail="initial_capital debe ser mayor que 0.",
        )

    # 1. Cargar precios históricos
    try:
        prices = _load_prices(request.ticker, request.start_date, request.end_date)
    except HTTPException:
        raise
    except Exception as exc:
        logger.error("Error cargando precios: %s", exc, exc_info=True)
        raise HTTPException(status_code=500, detail=f"Error cargando precios: {exc}")

    # 2. Instanciar estrategia
    try:
        strategy = _build_strategy(request)
    except HTTPException:
        raise
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Error construyendo estrategia: {exc}")

    # 3. Predicciones del modelo (solo model_signal)
    predicted_returns: Optional[pd.Series] = None
    if (request.strategy_name or "buy_and_hold") == "model_signal":
        try:
            predicted_returns = _load_model_predictions(
                db_url=DB_URL,
                ticker=request.ticker,
                model_name=request.model_name,  # type: ignore[arg-type]
                horizon=request.horizon,
                granularity=request.granularity,
                start=request.start_date,
                end=request.end_date,
            )
        except HTTPException:
            raise
        except Exception as exc:
            logger.error("Error cargando predicciones: %s", exc, exc_info=True)
            raise HTTPException(status_code=500, detail=f"Error cargando predicciones: {exc}")

    # 4. Aportaciones periódicas (legacy + nuevo sistema de tramos)
    contribution          = _build_contribution(request)
    contribution_schedule = _build_contribution_schedule(request)

    # 5. Sizing method
    try:
        sizing = SizingMethod(request.sizing_method)
    except ValueError:
        raise HTTPException(
            status_code=422,
            detail=f"sizing_method='{request.sizing_method}' no reconocido.",
        )

    # 6. Régimen fiscal
    tax_regime = TaxRegime(request.tax_regime)

    # 6b. Modelo de costes configurables
    from data_pipeline.backtest.transaction_costs import (  # noqa: PLC0415
        BROKER_PRESETS,
        DEFAULT_COST_MODEL,
        TransactionCostModel,
    )
    broker_preset_id = request.broker_preset
    if request.commission_bps is not None or request.slippage_bps is not None:
        # Valores explícitos — máxima prioridad
        commission_bps = request.commission_bps if request.commission_bps is not None else DEFAULT_COST_MODEL.commission_bps
        slippage_bps   = request.slippage_bps   if request.slippage_bps   is not None else DEFAULT_COST_MODEL.slippage_bps
        try:
            cost_model = TransactionCostModel(commission_bps=commission_bps, slippage_bps=slippage_bps)
        except ValueError as exc:
            raise HTTPException(status_code=422, detail=str(exc))
    elif broker_preset_id and broker_preset_id in BROKER_PRESETS:
        # Preset de broker
        p = BROKER_PRESETS[broker_preset_id]
        cost_model = TransactionCostModel(
            commission_bps=p["commission_bps"],
            slippage_bps=p["slippage_bps"],
        )
    else:
        # Backward compat: usar transaction_cost legacy como tasa total
        # Interpretamos el 50% como commission y 50% como slippage
        # (ambos serán correctamente trazados en el desglose)
        total_bps  = request.transaction_cost * 10_000
        slippage_bps = max(0.5, total_bps * 0.286)   # ≈ 2/7 del total como slippage
        commission_bps = max(0.0, total_bps - slippage_bps)
        try:
            cost_model = TransactionCostModel(commission_bps=commission_bps, slippage_bps=slippage_bps)
        except ValueError:
            cost_model = DEFAULT_COST_MODEL
        broker_preset_id = None

    # 7. Ejecutar backtest con el motor real
    try:
        result = _engine(
            prices=prices,
            strategy=strategy,
            initial_capital=request.initial_capital,
            sizing_method=sizing,
            fixed_fraction=request.fixed_fraction,
            kelly_half=request.kelly_half,
            allow_short=request.allow_short,
            cost_model=cost_model,
            predicted_returns=predicted_returns,
            ticker=request.ticker,
            force_liquidation=request.force_liquidation,
            granularity=request.granularity,
            periodic_contribution=contribution,
            contribution_schedule=contribution_schedule,
            tax_regime=tax_regime,
        )
    except Exception as exc:
        logger.error("Error en BacktestEngine: %s", exc, exc_info=True)
        raise HTTPException(status_code=500, detail=f"Error en el motor de backtest: {exc}")

    # 7b. Benchmark B&H — mismas aportaciones para comparación justa.
    bh_equity: Optional[pd.Series] = None
    if (request.strategy_name or "buy_and_hold") != "buy_and_hold":
        from data_pipeline.backtest.strategies import BuyAndHoldStrategy as _BH  # noqa: PLC0415
        try:
            _bh_result = _engine(
                prices=prices,
                strategy=_BH(),
                initial_capital=request.initial_capital,
                cost_model=cost_model,
                ticker=request.ticker,
                force_liquidation=request.force_liquidation,
                granularity=request.granularity,
                periodic_contribution=contribution,
                contribution_schedule=contribution_schedule,
                tax_regime=tax_regime,
            )
            bh_equity = _bh_result.equity_curve
        except Exception as exc:
            logger.warning(
                "Benchmark B&H no disponible (se omite del gráfico): %s", exc
            )

    # 8. Serializar resultado (con desglose de costes)
    costs_breakdown = {
        "commission_total_eur": round(result.cost_commission_eur, 4),
        "slippage_total_eur":   round(result.cost_slippage_eur, 4),
        "total_eur":            round(result.total_costs_eur, 4),
        "as_pct_of_capital":    round(result.total_costs_eur / request.initial_capital * 100, 4) if request.initial_capital > 0 else 0.0,
        "commission_bps_used":  result.commission_bps_used,
        "slippage_bps_used":    result.slippage_bps_used,
        "broker_preset":        broker_preset_id,
    }
    return _serialize_result(result, request, benchmark_equity=bh_equity, costs_breakdown=costs_breakdown)


