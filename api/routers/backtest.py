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
from fastapi import APIRouter, Depends, HTTPException
from sqlalchemy import create_engine
from sqlalchemy.engine import Engine

from api.auth.dependencies import get_verified_user
from api.backtest_concurrency import try_acquire_slot
from api.quota_db import (
    release as _release_quota,
    reserve as _reserve_quota,
    seconds_until_midnight_utc,
)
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

# Cuota diaria por usuario para POST /backtest/run (ver api/quota_db.py y
# migración 046_endpoint_quota.sql). Configurable por entorno para tests/
# staging; en producción se fija vía docker-compose.yml.
BACKTEST_DAILY_LIMIT: int = int(os.getenv("BACKTEST_DAILY_LIMIT", "10"))
_QUOTA_ENDPOINT_KEY = "backtest_run"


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
        raise HTTPException(status_code=500, detail="Error de base de datos.")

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


# Defaults de ModelSignalStrategy heredados de BacktestRequest, tal como
# los define el schema de Pydantic (api/schemas.py). Están calibrados para
# regresión (log-retorno esperado ~0.1%); no tienen sentido como umbral de
# probabilidad para un clasificador.
_REGRESSION_DEFAULT_BUY_THRESHOLD  = 0.001
_REGRESSION_DEFAULT_SELL_THRESHOLD = -0.001

# Umbral de decisión estándar para un clasificador binario: P(subida) > 0.5
# significa que el modelo asigna más de la mitad de la probabilidad a que
# suba. Se aplica solo cuando el request no ha personalizado el umbral
# (sigue en el default heredado de regresión) — si el caller pasa un valor
# explícito distinto (p.ej. 0.6, 0.7 para ser más conservador), se respeta.
_CLASSIFICATION_DEFAULT_THRESHOLD = 0.5


def _resolve_model_signal_thresholds(
    req: BacktestRequest, task_type: str
) -> Tuple[float, float]:
    """
    Resuelve (buy_threshold, sell_threshold) efectivos para ModelSignalStrategy.

    Para clasificación, si el request trae los defaults de regresión sin
    modificar (0.001 / -0.001), se sustituyen por el default de clasificación
    (0.5 / 0.5) — ver _CLASSIFICATION_DEFAULT_THRESHOLD. Un valor explícito
    distinto de esos defaults (p.ej. un barrido 0.3/0.5/0.7) se respeta tal cual.
    """
    if task_type != "classification":
        return req.buy_threshold, req.sell_threshold

    buy = req.buy_threshold
    if buy == _REGRESSION_DEFAULT_BUY_THRESHOLD:
        buy = _CLASSIFICATION_DEFAULT_THRESHOLD

    sell = req.sell_threshold
    if sell == _REGRESSION_DEFAULT_SELL_THRESHOLD:
        sell = _CLASSIFICATION_DEFAULT_THRESHOLD

    return buy, sell


def _build_strategy(req: BacktestRequest, task_type: Optional[str] = None):
    """
    Instancia la estrategia correcta según strategy_name.

    Args:
        task_type: "regression" | "classification" | None. Solo relevante
                   para strategy_name="model_signal"; determina cómo
                   ModelSignalStrategy interpreta buy_threshold/sell_threshold
                   (log-retorno vs P(subida) ∈ [0,1]). Debe venir de
                   metadata.task_type (ver _load_model_predictions), no
                   inferirse aquí.
    """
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
        effective_task_type = task_type or "regression"
        buy, sell = _resolve_model_signal_thresholds(req, effective_task_type)
        return ModelSignalStrategy(
            task_type=effective_task_type,
            buy_threshold=buy,
            sell_threshold=sell,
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
) -> Tuple[Optional[pd.Series], Optional[pd.Series], str, str]:
    """
    Genera predicciones OOS usando el modelo ML especificado.

    Ramifica por metadata.task_type (viene serializado en el .pkl, ver
    ModelMetadata.task_type en data_pipeline/ml/serialization.py):
      - regression:     model.predict() = log-retorno predicho.
      - classification: model.predict_proba()[:, 1] = P(subida) ∈ [0,1].
                        NUNCA se usa model.predict() para clasificación:
                        para xgboost_clf/random_forest_clf/stacking_clf
                        devuelve una etiqueta dura {0,1}, no un retorno,
                        y tratarla como tal anula cualquier umbral configurado.

    Returns:
        (predicted_returns, predicted_probs, task_type, trained_at) —
        exactamente uno de los dos Series es no-None, según task_type.
        trained_at es metadata.trained_at (ISO 8601), propagado hasta
        BacktestResponse.model_trained_at (ver _serialize_result).
    """
    from data_pipeline.ml.ml_contract import _reconstruct_inference_X, apply_scaler_state  # noqa: PLC0415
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
        # FileNotFoundError de get_best_model() puede incluir la ruta completa
        # de MODEL_DIR y, en el peor caso, el texto de una excepción de joblib
        # al deserializar un .pkl corrupto — no es un mensaje "propio" seguro
        # de reflejar tal cual.
        logger.warning(
            "get_best_model() sin candidatos para %s/%s/h%d/%s: %s",
            ticker, granularity, horizon, model_name, exc, exc_info=True,
        )
        raise HTTPException(
            status_code=404,
            detail=f"No se encontró modelo '{model_name}' entrenado para {ticker}.",
        )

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
        logger.error("Error al cargar features para %s: %s", ticker, exc, exc_info=True)
        raise HTTPException(status_code=500, detail="Error al cargar features.")

    # Escalado ridge/lasso sobre X COMPLETO, antes de predecir y de recortar
    # por fechas (B6). Transformación fila a fila: no depende del rango.
    X = apply_scaler_state(X, metadata.scaler_state)

    mask = (dates >= pd.Timestamp(start)) & (dates <= pd.Timestamp(end))
    if not mask.any():
        raise HTTPException(
            status_code=404,
            detail=f"Sin datos de features para {ticker} entre {start} y {end}.",
        )

    # B6: predecir sobre X COMPLETO y recortar la máscara [start, end]
    # DESPUÉS de predecir -- nunca antes. model.predict()/predict_proba()
    # (gru.py y lstm.py) anteponen `lookback-1` filas de ceros sintéticos a
    # lo que reciban, asumiendo implícitamente que ese input empieza en el
    # origen real de los datos. Si se recorta X a [start, end] ANTES de
    # predecir, cualquier start_date posterior al arranque real del
    # histórico descarta filas reales anteriores que existían -- y el
    # padding de ceros ocupa su lugar, degradando las primeras
    # `lookback-1` predicciones del rango pedido. Prediciendo sobre X
    # completo, el padding de ceros solo afecta a las primeras
    # `lookback-1` filas del histórico real (donde no hay alternativa),
    # nunca a las primeras filas del rango que pidió el usuario.
    if metadata.task_type == "classification":
        proba_full = model.predict_proba(X)[:, 1]
        predicted_probs_full = pd.Series(
            proba_full.astype(float), index=dates, name="predicted_prob"
        )
        predicted_probs = predicted_probs_full.loc[mask]
        return None, predicted_probs, metadata.task_type, metadata.trained_at

    preds_full = model.predict(X)
    predicted_returns_full = pd.Series(
        preds_full.astype(float), index=dates, name="predicted_return"
    )
    predicted_returns = predicted_returns_full.loc[mask]
    return predicted_returns, None, metadata.task_type, metadata.trained_at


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
    bh_result=None,
    costs_breakdown: Optional[dict] = None,
    model_trained_at: Optional[str] = None,
) -> BacktestResponse:
    """
    Convierte BacktestResult → BacktestResponse serializable por FastAPI.
    Maneja pd.Series (equity_curve), numpy types y NaN.

    Args:
        result:           BacktestResult del motor principal.
        req:              Request original (para defaults y metadatos).
        bh_result:        BacktestResult COMPLETO del benchmark buy & hold
                          (mismo activo y mismas aportaciones/retiradas que
                          la estrategia) — B2: se conserva entero, no solo
                          su equity_curve, para poder leer
                          bh_result.metrics["total_return_pct"] (mismo
                          denominador — total_contributed — que
                          result.metrics["total_return_pct"]). None si el
                          benchmark no pudo calcularse (ver logger.warning
                          en run_backtest); en ese caso benchmark_return y
                          alpha quedan en None, nunca en 0 (un 0 se
                          confundiría con un benchmark real de retorno
                          plano).
        model_trained_at: metadata.trained_at del modelo (solo
                          strategy_name='model_signal'). None en cualquier
                          otro caso.
    """
    m  = result.metrics
    ts = result.tax_summary

    benchmark_equity = bh_result.equity_curve if bh_result is not None else None

    # ── Lookup benchmark por fecha (solo para pintar la curva) ────────────────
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

    strategy_total_return = _safe_float(m.get("total_return_pct", 0.0)) / 100.0

    # ── B2: benchmark_return / alpha desde el bh_result COMPLETO ─────────────
    # bh_result.metrics["total_return_pct"] ya está normalizado por su
    # propio total_contributed (ver compute_all_metrics) — mismo
    # denominador que strategy_total_return porque bh_result se ejecuta con
    # idéntico periodic_contribution/contribution_schedule que la
    # estrategia (ver run_backtest() más abajo). NUNCA se cae a 0: si el
    # B&H falló, ambos campos quedan en None.
    bm_return: Optional[float] = None
    alpha: Optional[float] = None
    if bh_result is not None:
        bh_total_return_pct = bh_result.metrics.get("total_return_pct")
        if bh_total_return_pct is not None and bh_total_return_pct == bh_total_return_pct:  # descarta NaN
            bm_return = float(bh_total_return_pct) / 100.0
            alpha = round(strategy_total_return - bm_return, 6)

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
        alpha=alpha,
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
        model_trained_at=model_trained_at,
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


def _execute_backtest(request: BacktestRequest) -> BacktestResponse:
    """
    Ejecuta el backtest completo para el período [start_date, end_date].

    Estrategias:
      - buy_and_hold:    compra t=0, mantiene hasta el final.
      - mean_reversion:  señal por momentum inverso / media móvil / modelo.
      - model_signal:    señal del modelo ML con umbrales de confianza.

    Cuerpo real del endpoint POST /run — extraído a función propia para que
    el handler del router (más abajo) pueda envolverlo con el hueco de
    concurrencia y la reserva de cuota (orden: auth -> hueco -> cuota ->
    ejecución) sin anidar todo este cuerpo dentro de un único `with`.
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
        raise HTTPException(status_code=500, detail="Error cargando precios.")

    # 2. Predicciones del modelo (solo model_signal) — se cargan ANTES de
    #    construir la estrategia porque metadata.task_type (regression vs
    #    classification) determina cómo ModelSignalStrategy interpreta
    #    buy_threshold/sell_threshold (log-retorno vs P(subida)).
    predicted_returns: Optional[pd.Series] = None
    predicted_probs:   Optional[pd.Series] = None
    model_task_type:   Optional[str]       = None
    model_trained_at:  Optional[str]       = None
    if (request.strategy_name or "buy_and_hold") == "model_signal":
        try:
            predicted_returns, predicted_probs, model_task_type, model_trained_at = (
                _load_model_predictions(
                    db_url=DB_URL,
                    ticker=request.ticker,
                    model_name=request.model_name,  # type: ignore[arg-type]
                    horizon=request.horizon,
                    granularity=request.granularity,
                    start=request.start_date,
                    end=request.end_date,
                )
            )
        except HTTPException:
            raise
        except Exception as exc:
            logger.error("Error cargando predicciones: %s", exc, exc_info=True)
            raise HTTPException(status_code=500, detail="Error cargando predicciones.")

    # 3. Instanciar estrategia (con task_type del modelo, si aplica)
    try:
        strategy = _build_strategy(request, task_type=model_task_type)
    except HTTPException:
        raise
    except Exception as exc:
        logger.error("Error construyendo estrategia '%s': %s", request.strategy_name, exc, exc_info=True)
        raise HTTPException(status_code=500, detail="Error construyendo estrategia.")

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
            predicted_probs=predicted_probs,
            ticker=request.ticker,
            force_liquidation=request.force_liquidation,
            granularity=request.granularity,
            horizon=request.horizon,
            periodic_contribution=contribution,
            contribution_schedule=contribution_schedule,
            tax_regime=tax_regime,
        )
    except Exception as exc:
        logger.error("Error en BacktestEngine: %s", exc, exc_info=True)
        raise HTTPException(status_code=500, detail="Error en el motor de backtest.")

    # 7b. Benchmark B&H — mismas aportaciones para comparación justa (B2).
    # Se conserva el BacktestResult COMPLETO (no solo equity_curve) para
    # poder leer bh_result.metrics["total_return_pct"] en _serialize_result,
    # que tiene el mismo denominador (total_contributed) que el de la
    # estrategia. Si la estrategia YA es buy_and_hold, es su propio
    # benchmark — no hace falta re-ejecutar el motor. Si el B&H falla,
    # bh_result queda en None y _serialize_result deja benchmark_return/
    # alpha en None (nunca en 0) — se registra el error para diagnóstico.
    if (request.strategy_name or "buy_and_hold") == "buy_and_hold":
        bh_result = result
    else:
        from data_pipeline.backtest.strategies import BuyAndHoldStrategy as _BH  # noqa: PLC0415
        try:
            bh_result = _engine(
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
        except Exception as exc:
            bh_result = None
            logger.warning(
                "Benchmark B&H no disponible (benchmark_return/alpha quedan "
                "en null): %s", exc, exc_info=True,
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
    return _serialize_result(
        result, request, bh_result=bh_result, costs_breakdown=costs_breakdown,
        model_trained_at=model_trained_at,
    )


# =========================================================================== #
# POST /run — handler del router: auth -> hueco -> cuota -> ejecución          #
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
        429: {"description": "Sin hueco de concurrencia (reason='busy') o cuota diaria agotada (reason='daily_quota_exceeded')."},
    },
)
def run_backtest(
    request: BacktestRequest,
    current_user: dict = Depends(get_verified_user),
) -> BacktestResponse:
    """
    Handler HTTP de POST /run. Orden de comprobaciones: autenticación
    (Depends, ya resuelto al llegar aquí) -> hueco de concurrencia -> cuota
    diaria -> ejecución real del backtest (_execute_backtest). El hueco de
    concurrencia se comprueba ANTES que la cuota para no consumir cuota de
    un usuario cuyo request ni siquiera va a ejecutarse (ver item 7 del plan).

    Si _execute_backtest termina en un error del SERVIDOR (5xx -- fallo de
    BD, del motor, o cualquier excepción no controlada que Starlette
    traduciría en un 500 genérico), la unidad de cuota ya reservada se
    devuelve (item 7): un 5xx es un fallo nuestro, no un uso real que deba
    contar contra el límite diario del usuario. Un 4xx (parámetros
    inválidos, ticker/modelo no encontrado) sí consume cuota -- el usuario
    hizo una petición real, aunque estuviera mal formada.
    """
    if request.initial_capital <= 0:
        raise HTTPException(status_code=422, detail="initial_capital debe ser mayor que 0.")

    with try_acquire_slot() as lock_conn:
        if lock_conn is None:
            raise HTTPException(
                status_code=429,
                headers={"Retry-After": "30"},
                detail={
                    "error": "rate_limit_exceeded",
                    "reason": "busy",
                    "endpoint": _QUOTA_ENDPOINT_KEY,
                    "retry_after_sec": 30,
                },
            )

        if not _reserve_quota(current_user["id"], _QUOTA_ENDPOINT_KEY, BACKTEST_DAILY_LIMIT):
            retry_after = seconds_until_midnight_utc()
            raise HTTPException(
                status_code=429,
                headers={"Retry-After": str(retry_after)},
                detail={
                    "error": "rate_limit_exceeded",
                    "reason": "daily_quota_exceeded",
                    "endpoint": _QUOTA_ENDPOINT_KEY,
                    "limit": BACKTEST_DAILY_LIMIT,
                    "retry_after_sec": retry_after,
                },
            )

        try:
            return _execute_backtest(request)
        except HTTPException as exc:
            if exc.status_code >= 500:
                _release_quota(current_user["id"], _QUOTA_ENDPOINT_KEY)
            raise
        except Exception:
            _release_quota(current_user["id"], _QUOTA_ENDPOINT_KEY)
            raise


