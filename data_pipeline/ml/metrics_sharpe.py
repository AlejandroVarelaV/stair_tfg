"""
data_pipeline/ml/metrics_sharpe.py
====================================
Sharpe ratio como métrica de optimización para modelos de árbol (XGBoost,
RandomForest) — feval para XGBoost y scorer para scikit-learn.

MOTIVACIÓN (Bailey & López de Prado, 2014):
  Las métricas MSE/MAE optimizan la magnitud del error, no la utilidad
  económica del trader. Un modelo con MAE bajo puede producir Sharpe
  negativo si sus errores se concentran en días de alta volatilidad.
  El Sharpe OOS mide directamente lo que importa: ¿genera la señal
  retornos ajustados por riesgo positivos?

ANTI-LEAKAGE POR CONSTRUCCIÓN:
  y_true[t] es el retorno realizado en [t, t+horizon_days), ya alineado
  por ml_contract.load_feature_matrix() con shift(-horizon). No se aplica
  ningún shift adicional aquí.

CORRECCIÓN PARA RETORNOS SOLAPADOS (horizon > 1):
  Los retornos de horizonte largo se solapan (y[t] y y[t+1] comparten
  horizon-1 días). Esto infla la autocorrelación y reduce la varianza
  efectiva, sobreestimando el Sharpe si se calcula naïvamente.
  Corrección: dividir std por sqrt(horizon_days). Esta aproximación es
  equivalente a Newey-West(1) para retornos no solapados uniformes.
  Para un tratamiento completo: Lo (1991), "Long-Term Memory in Stock
  Market Prices", Econometrica.

REFERENCIAS:
  - Bailey, D., López de Prado, M. (2014). "The Deflated Sharpe Ratio."
    SSRN: https://papers.ssrn.com/sol3/papers.cfm?abstract_id=2460551
  - Sharpe, W. F. (1994). "The Sharpe Ratio." JPM 21(1), 49-58.
  - Lo, A. W. (2002). "The Statistics of Sharpe Ratios." FAJ 58(4), 36-52.
"""

from __future__ import annotations

from typing import Callable, Optional, Tuple

import numpy as np
from scipy import stats as _stats

# ── Constantes ─────────────────────────────────────────────────────────────── #

# Mínimas observaciones para que el Sharpe sea estadísticamente no trivial.
# Con < 30 observaciones el error estándar del Sharpe supera ±1, haciendo
# el resultado inútil como señal de optimización.
_MIN_OBS: int = 30

# Factor de anualización por defecto (días de trading).
_ANNUALIZATION_DEFAULT: float = 252.0

# Factores de anualización por granularidad.
# Número de períodos independientes por año según la frecuencia de la señal.
_ANNUALIZATION_BY_GRANULARITY: dict = {"daily": 252.0, "weekly": 52.0, "monthly": 12.0}


# =========================================================================== #
# Función central                                                               #
# =========================================================================== #


def sharpe_from_predictions(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    horizon_days: int,
    annualization_factor: float = _ANNUALIZATION_DEFAULT,
    apply_signal_threshold: bool = False,
) -> float:
    """
    Sharpe ratio anualizado que produciría una estrategia basada en las
    predicciones del modelo, calculado directamente sobre (y_true, y_pred).

    Diseño
    ------
    Para regresores:
      - Si apply_signal_threshold=False: posición = clip(y_pred, -1, 1)
        (fracción de capital proporcional a la señal).
      - Si apply_signal_threshold=True:  posición = sign(y_pred)
        (long/short binario según el signo de la predicción).
    Para clasificadores binarios (y_pred ∈ [0, 1]):
      - Si apply_signal_threshold=True:  posición = 1 si y_pred > 0.5.
      - Si apply_signal_threshold=False: posición = y_pred (fracción continua).

    Corrección para retornos solapados (horizon_days > 1):
      std efectivo = std_naïve / sqrt(horizon_days).
      Esto reduce el Sharpe aparente que se inflaría por la autocorrelación
      de retornos multi-período.

    Parameters
    ----------
    y_true : np.ndarray
        Retornos realizados. Ya alineados por ml_contract (shift=-horizon).
    y_pred : np.ndarray
        Predicciones del modelo (log-retornos para regresores, probabilidades
        P(subida) ∈ [0,1] para clasificadores).
    horizon_days : int
        Horizonte de la predicción (1, 5, 21). Determina la corrección de
        solapamiento y el factor de anualización.
    annualization_factor : float
        Número de períodos de horizon_days en un año.
        Default 252 (días de trading). Para datos semanales usar 52/horizon.
    apply_signal_threshold : bool
        Si True, usa señal binaria (sign/threshold). Si False, usa señal
        continua (fracción de capital).

    Returns
    -------
    float
        Sharpe ratio anualizado. Devuelve 0.0 si:
          - menos de _MIN_OBS observaciones,
          - varianza de retornos de estrategia = 0,
          - y_pred todo NaN.
    """
    y_true = np.asarray(y_true, dtype=float).ravel()
    y_pred = np.asarray(y_pred, dtype=float).ravel()

    # Descartar NaNs
    valid = np.isfinite(y_true) & np.isfinite(y_pred)
    y_true = y_true[valid]
    y_pred = y_pred[valid]

    if len(y_true) < _MIN_OBS:
        return 0.0

    # ── Construir posición ───────────────────────────────────────────────── #
    if apply_signal_threshold:
        position = np.sign(y_pred)
        # Para clasificadores: sign(p - 0.5) — long si p > 0.5, short si < 0.5
        # (equivalente a sign(y_pred) cuando y_pred ∈ {0,1}, y al threshold
        # cuando y_pred ∈ [0,1] continuo)
        position = np.where(y_pred > 0.5, 1.0, np.where(y_pred < 0.5, -1.0, 0.0))
    else:
        # Señal continua: clip a [-1, 1] para evitar apalancamiento excesivo
        position = np.clip(y_pred, -1.0, 1.0)

    # ── Retornos de la estrategia ─────────────────────────────────────────── #
    strategy_returns = position * y_true

    mean_ret = np.mean(strategy_returns)
    std_ret  = np.std(strategy_returns, ddof=1)

    # Umbral de tolerancia: std < 1e-10 se trata como varianza nula.
    # `== 0.0` no es fiable para arrays de valores casi-idénticos en float64.
    if std_ret < 1e-10 or not np.isfinite(std_ret):
        return 0.0

    # ── Sharpe anualizado con corrección de solapamiento ─────────────────── #
    # Para retornos de horizonte h, hay annualization_factor/h períodos/año.
    # Usar sqrt(periods_per_year) = sqrt(252/h) en lugar de sqrt(252) es
    # equivalente a la corrección "dividir el Sharpe por sqrt(h)" sobre la
    # medida naïve (que trataría h-day returns como diarios con sqrt(252)).
    # Esto reduce el Sharpe a medida que crece h, penalizando la menor
    # frecuencia de señales independientes disponibles por año.
    periods_per_year = annualization_factor / float(horizon_days)
    sharpe = (mean_ret / std_ret) * np.sqrt(periods_per_year)

    if not np.isfinite(sharpe):
        return 0.0

    return float(sharpe)


# =========================================================================== #
# Probabilistic Sharpe Ratio (PSR) y Deflated Sharpe Ratio (DSR)               #
# Bailey & López de Prado (2014), SSRN 2460551                                 #
# =========================================================================== #

# Constante de Euler-Mascheroni — usada en la aproximación de E[max_SR].
_EULER_MASCHERONI: float = 0.5772156649015328


def probabilistic_sharpe_ratio(
    sr_obs: float,
    T: int,
    skewness: float,
    kurtosis: float,
    sr_benchmark: float = 0.0,
) -> float:
    """
    Probabilistic Sharpe Ratio (PSR) — Bailey & López de Prado (2014).

    PSR(SR*) = Φ[(SR_hat - SR*) · sqrt(T-1) / sqrt(1 - γ3·SR_hat + (γ4-1)/4·SR_hat²)]

    Mide P(SR_true > sr_benchmark | SR_hat observado en T observaciones).

    IMPORTANTE: sr_obs debe ser el Sharpe POR PERÍODO (no anualizado).
    Si se dispone del Sharpe anualizado SR_ann y T períodos:
      sr_obs_periodico = SR_ann / sqrt(periods_per_year)

    Parameters
    ----------
    sr_obs : float
        Sharpe ratio OBSERVADO (por período, no anualizado).
    T : int
        Número de observaciones (períodos).
    skewness : float
        Asimetría de los retornos (γ3). Normal: 0.
    kurtosis : float
        Curtosis de los retornos (γ4, raw, NO excess). Normal: 3.
    sr_benchmark : float
        Sharpe ratio de referencia, por defecto 0.

    Returns
    -------
    float
        Probabilidad en [0, 1]. NaN si los datos son insuficientes o
        la expresión bajo la raíz es negativa.

    References
    ----------
    Bailey, D., & López de Prado, M. (2014).
    "The Deflated Sharpe Ratio." SSRN 2460551.
    """
    if T <= 1:
        return float("nan")

    denom_sq = 1.0 - skewness * sr_obs + (kurtosis - 1.0) / 4.0 * sr_obs ** 2
    if denom_sq <= 0:
        return float("nan")

    z = (sr_obs - sr_benchmark) * np.sqrt(T - 1) / np.sqrt(denom_sq)
    return float(_stats.norm.cdf(z))


def deflated_sharpe_ratio(
    sr_obs: float,
    T: int,
    skewness: float,
    kurtosis: float,
    n_trials: int,
    sr_std_across_trials: float,
) -> float:
    """
    Deflated Sharpe Ratio (DSR) — Bailey & López de Prado (2014).

    Corrige el sesgo de selección del mejor de N_trials trials:
      DSR = PSR(E[max_SR_from_N_trials])

    La máxima SR esperada entre N_trials se aproxima por:
      E[max_SR] = sr_std · ((1-γ)·Φ⁻¹(1-1/N) + γ·Φ⁻¹(1-1/(N·e)))

    donde γ ≈ 0.5772 (Euler-Mascheroni) y e ≈ 2.718.

    Parameters
    ----------
    sr_obs : float
        Sharpe ratio del MEJOR trial (por período, no anualizado).
    T : int
        Número de observaciones usadas para estimar sr_obs.
    skewness : float
        Asimetría de los retornos del mejor trial.
    kurtosis : float
        Curtosis (raw, no excess) del mejor trial.
    n_trials : int
        Número de trials (hiperparámetros / modelos) evaluados.
    sr_std_across_trials : float
        Desviación estándar de los Sharpe ratio entre todos los trials.
        Captura la varianza interna de la búsqueda — cuanto mayor, más
        severa es la penalización por selección múltiple.

    Returns
    -------
    float
        Probabilidad DSR en [0, 1]. Si n_trials <= 1 delega en PSR(sr_benchmark=0).

    References
    ----------
    Bailey, D., & López de Prado, M. (2014).
    "The Deflated Sharpe Ratio." SSRN 2460551, eq. 10.
    """
    if n_trials <= 1 or sr_std_across_trials <= 0:
        return probabilistic_sharpe_ratio(sr_obs, T, skewness, kurtosis, sr_benchmark=0.0)

    z1 = _stats.norm.ppf(1.0 - 1.0 / n_trials)
    z2 = _stats.norm.ppf(1.0 - 1.0 / (n_trials * np.e))

    sr_max_expected = sr_std_across_trials * (
        (1.0 - _EULER_MASCHERONI) * z1 + _EULER_MASCHERONI * z2
    )

    return probabilistic_sharpe_ratio(sr_obs, T, skewness, kurtosis, sr_benchmark=sr_max_expected)


def dsr_from_annualized(
    sr_obs_annualized: float,
    sr_std_across_trials_annualized: float,
    skewness: float,
    kurtosis: float,
    t_obs: int,
    horizon: int,
    periods_per_year: float,
    n_trials: int,
) -> Optional[float]:
    """
    Núcleo compartido de conversión de unidades para el DSR (OPT-04).

    deflated_sharpe_ratio() espera sr_obs y sr_std_across_trials POR PERÍODO
    (no anualizados) y T = observaciones IID. Los callers (run_optuna_study.py,
    hpo.py) solo conocen valores ANUALIZADOS y T crudo (retornos solapados si
    horizon > 1): esta función hace la ÚNICA conversión correcta para que
    ambos no puedan volver a divergir (bug histórico: hpo.py pasaba unidades
    anualizadas y T crudo directamente a deflated_sharpe_ratio, saturando el
    DSR a ~1.0 o colapsándolo a ~0).

    Conversión
    ----------
    - sr_obs y sr_std se dividen por sqrt(periods_per_year) para pasar de
      anualizado a per-período. Deben convertirse con el MISMO factor o el
      benchmark sr_max_expected queda en una escala distinta a sr_obs.
    - T se corrige a T_efectivo = t_obs // horizon: los retornos de
      horizonte h > 1 se solapan (cada fila comparte h-1 días con la
      siguiente), por lo que T bruto sobrecuenta observaciones IID.
      Para h=1 no hay solapamiento y T_efectivo == t_obs.

    Parameters
    ----------
    sr_obs_annualized : float
        Sharpe ratio anualizado del mejor trial/candidato.
    sr_std_across_trials_annualized : float
        Desviación estándar (anualizada) de los Sharpe entre trials.
    skewness, kurtosis : float
        Estadísticos de los retornos del mejor trial (kurtosis raw, no excess).
    t_obs : int
        Observaciones de validación crudas (sin ajustar por solapamiento).
    horizon : int
        Horizonte de la predicción, usado para T_efectivo = t_obs // horizon.
    periods_per_year : float
        Períodos independientes por año (annualization_factor / horizon).
    n_trials : int
        Número de trials/candidatos evaluados (penalización por selección
        múltiple).

    Returns
    -------
    Optional[float]
        DSR en [0, 1], o None si T_efectivo < 2 o sr_std <= 0 (piso: datos
        insuficientes para una estimación no trivial).
    """
    t_effective = t_obs // horizon
    if t_effective < 2 or sr_std_across_trials_annualized <= 0:
        return None

    sqrt_ppy = np.sqrt(periods_per_year)
    sr_obs_pp = sr_obs_annualized / sqrt_ppy
    sr_std_pp = sr_std_across_trials_annualized / sqrt_ppy

    return deflated_sharpe_ratio(
        sr_obs=sr_obs_pp,
        T=t_effective,
        skewness=skewness,
        kurtosis=kurtosis,
        n_trials=n_trials,
        sr_std_across_trials=sr_std_pp,
    )


# =========================================================================== #
# Adaptador XGBoost feval                                                       #
# =========================================================================== #


def sharpe_xgboost_feval(
    horizon_days: int,
    annualization_factor: float = _ANNUALIZATION_DEFAULT,
) -> Callable:
    """
    Closure que devuelve la función feval compatible con XGBoost.

    XGBoost llama a feval(preds, dtrain) → (name: str, value: float).
    Por convención, valores más altos son mejores cuando se pasa
    ``maximize=True`` al study de Optuna o se configura el booster
    con ``maximize=True``.

    Uso en Optuna:
        study.optimize(
            lambda trial: objective_with_sharpe_feval(trial, horizon_days),
            direction="maximize",
        )

    Uso directo en XGBoost (ejemplo):
        model.fit(
            X_train, y_train,
            eval_set=[(X_val, y_val)],
            eval_metric=sharpe_xgboost_feval(horizon_days=5),
            verbose=False,
        )

    Parameters
    ----------
    horizon_days : int
        Horizonte de la predicción. Se pasa a sharpe_from_predictions().
    annualization_factor : float
        Factor de anualización. Default 252.

    Returns
    -------
    Callable
        Función con firma (preds: np.ndarray, dtrain: xgb.DMatrix) → (str, float).
    """
    def _feval(preds: np.ndarray, dtrain) -> Tuple[str, float]:
        y_true = dtrain.get_label()
        sharpe = sharpe_from_predictions(
            y_true=y_true,
            y_pred=preds,
            horizon_days=horizon_days,
            annualization_factor=annualization_factor,
        )
        return "sharpe", sharpe

    _feval.__name__ = f"sharpe_feval_h{horizon_days}"
    return _feval


# =========================================================================== #
# Adaptador scikit-learn scorer                                                 #
# =========================================================================== #


def make_sharpe_scorer(
    horizon_days: int,
    annualization_factor: float = _ANNUALIZATION_DEFAULT,
):
    """
    Devuelve un scorer compatible con scikit-learn para RandomForest, Ridge,
    Lasso y cualquier estimador que siga la API sklearn.

    Compatible con cross_val_score(), GridSearchCV y TimeSeriesSplit.

    Uso:
        from sklearn.model_selection import cross_val_score
        scorer = make_sharpe_scorer(horizon_days=5)
        scores = cross_val_score(rf_model, X, y, cv=tscv, scoring=scorer)

    Parameters
    ----------
    horizon_days : int
        Horizonte de la predicción.
    annualization_factor : float
        Factor de anualización. Default 252.

    Returns
    -------
    sklearn scorer
        Callable compatible con sklearn.model_selection utilities.
    """
    from sklearn.metrics import make_scorer  # lazy import — sklearn opcional  # noqa: PLC0415

    def _sharpe_score(y_true: np.ndarray, y_pred: np.ndarray) -> float:
        return sharpe_from_predictions(
            y_true=y_true,
            y_pred=y_pred,
            horizon_days=horizon_days,
            annualization_factor=annualization_factor,
        )

    return make_scorer(
        _sharpe_score,
        greater_is_better=True,
    )
