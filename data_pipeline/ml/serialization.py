"""
data_pipeline/ml/serialization.py
====================================
Capa de serialización de modelos para la Plataforma S&P500.

RESPONSABILIDADES:
  1. Definir ModelMetadata — dataclass tipado que acompaña a cada modelo.
  2. save_model() — serializa modelo + metadata con joblib.
  3. load_model() — deserializa y valida el payload.
  4. get_best_model() — selecciona el mejor modelo disponible en disco
     según directional_accuracy OOS.

RELACIÓN CON ml_contract.save_model / load_model:
  ml_contract.py tiene sus propias save_model/load_model que usan un
  payload dict {"model": ..., "metadata": dict}. Esta capa extiende ese
  contrato: el payload en disco tiene exactamente la misma estructura para
  compatibilidad, pero el campo "metadata" aquí es un ModelMetadata
  dataclass serializado como dict (via dataclasses.asdict), de modo que
  load_model() puede reconstruir el dataclass tipado.

  Convención de nombre de fichero (esta capa):
    models/{ticker}_{granularity}_{horizon}d_{model_name}_{YYYYMMDD_HHMMSS}.pkl
  Ejemplo:
    models/SPY_daily_1d_xgboost_20260418_143022.pkl

  La convención de ml_contract es ligeramente distinta
  ({ticker}_{granularity}_{model_type}_{horizon}d_{timestamp}.pkl).
  Esta capa usa la del prompt del Ingeniero 3 por coherencia con la API.

CONVENCIÓN DE DIRECTORIOS:
  El directorio base de modelos se configura en settings.yaml:
    models.model_dir: "models/"
  Las funciones aceptan model_dir como parámetro para override en tests.
"""

from __future__ import annotations

import dataclasses
import glob
import io
import logging
import os
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional, Tuple

import joblib

from data_pipeline.ml.models.base import BaseForecaster
from data_pipeline.ml.models.registry import get_model_class

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Constantes
# ---------------------------------------------------------------------------

DEFAULT_MODEL_DIR: str = "models/"

# Formato de timestamp en el nombre de fichero
_TIMESTAMP_FMT: str = "%Y%m%d_%H%M%S"

# Clave de métrica primaria para selección del mejor modelo.
# oos_sharpe es el objetivo económico declarado del sistema (migración 026).
# Fallback: directional_acc para pkl legacy sin oos_sharpe (pre-migración 023).
_PRIMARY_METRIC: str = "oos_sharpe"


# ---------------------------------------------------------------------------
# ModelMetadata — dataclass tipado
# ---------------------------------------------------------------------------


@dataclass
class ModelMetadata:
    """
    Metadatos que acompañan a cada modelo serializado.

    Permite a la API validar que carga el modelo correcto, comparar
    modelos entre sí (tabla de performance) y reconstruir el modelo
    desde disco sin conocer la clase original.

    Campos obligatorios
    -------------------
    model_name : str
        Identificador del modelo. Clave en MODEL_REGISTRY.
        Ejemplos: "xgboost", "lstm", "ridge".
    ticker : str
        Activo financiero sobre el que se entrenó. E.g. "SPY".
    granularity : str
        Resolución temporal: "daily" | "weekly" | "monthly".
    horizon : int
        Períodos hacia adelante predichos. E.g. 1, 5, 21.
    task_type : str
        "regression" | "classification".
    feature_cols : list of str
        Columnas de features usadas en el entrenamiento (mismo orden).
        Imprescindible para que predict() reciba las columnas correctas.
    oos_metrics : dict
        Métricas out-of-sample consolidadas del walk-forward.
        Regresión:      mae, rmse, r2, directional_accuracy.
        Clasificación:  accuracy, f1, roc_auc, directional_accuracy.
    directional_acc : float
        Métrica principal para selección del mejor modelo.
        Separada de oos_metrics para acceso O(1) sin parsear el dict.
    trained_at : str
        Timestamp ISO 8601 UTC del momento de serialización.
    n_train_samples : int
        Número total de muestras usadas en el entrenamiento final
        (sobre todo el dataset, tras walk-forward validation).
    model_params : dict
        Hiperparámetros del modelo (get_params()). Permite reconstruir
        una instancia con los mismos parámetros.

    Campos opcionales
    -----------------
    fold_metrics : list of dict
        Métricas por fold del walk-forward. Útil para diagnóstico.
    quality_filter : list of str
        Filtro de calidad aplicado al cargar datos. Por defecto
        ["ok", "warning", "unvalidated"].
    model_path : str
        Ruta completa al fichero .pkl (se rellena en save_model()).
    """

    # Obligatorios
    model_name: str
    ticker: str
    granularity: str
    horizon: int
    task_type: str
    feature_cols: List[str]
    oos_metrics: Dict[str, float]
    directional_acc: float
    trained_at: str
    n_train_samples: int
    model_params: Dict[str, Any]

    # Métrica primaria de selección (migración 026).
    # Sharpe OOS walk-forward anualizado. None para pkl legacy (pre-migración 023).
    oos_sharpe: Optional[float] = None

    # Opcionales con defaults
    fold_metrics: List[Dict[str, float]] = field(default_factory=list)
    quality_filter: List[str] = field(
        default_factory=lambda: ["ok", "warning", "unvalidated"]
    )
    model_path: str = ""
    is_calibrated: bool = False  # True si se aplicó calibración isotónica post-hoc (clasificadores)

    # Frente B — feature-sets por modelo
    nan_passthrough_cols: List[str] = field(default_factory=list)
    # Columnas excluidas del valid_mask (conservan NaN para modelos NaN-nativos o
    # antes de imputación). Vacío para modelos v1 (compatibilidad backward).

    imputation_mechanism: str = "none"
    # "none"              → sin imputación (NaN-nativo o núcleo sin extras)
    # "median_fold_aware" → mediana del fold de train; banderas _available añadidas

    imputation_constants: Dict[str, float] = field(default_factory=dict)
    # Medianas de la ventana final de entrenamiento por columna imputada.
    # Claves: nombre de columna extra (ej. "tlt_return_21d").
    # Valores: mediana (float) calculada sobre TODO el dataset de train final.
    # Vacío si imputation_mechanism == "none".

    scaler_state: Optional[Dict[str, Any]] = None
    # Estado del StandardScaler fold-aware para modelos lineales (ridge/lasso).
    # Claves: "mean_" (list), "scale_" (list), "feature_names" (list of str).
    # None para todos los demás modelos (LSTM/GRU tienen scaler interno;
    # XGBoost/RF no necesitan escalado). Backward-compat: old .pkl sin este
    # campo → from_dict() usa default None y predict() no escala.

    run_tag: Optional[str] = None
    # "hpo" | "default" | None (legacy).
    # Diferencia los dos runs del doble reentrenamiento definitivo.
    # Aparece en el nombre del pkl y en model_runs.run_tag.

    # ------------------------------------------------------------------ #
    # Métodos de conveniencia                                             #
    # ------------------------------------------------------------------ #

    def to_dict(self) -> Dict[str, Any]:
        """
        Serializa el dataclass a dict para almacenamiento y API response.

        Returns
        -------
        dict
            Representación plana del metadata. Compatible con el formato
            que espera ml_contract.load_model() en el campo "metadata".
        """
        return dataclasses.asdict(self)

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "ModelMetadata":
        """
        Reconstruye el dataclass desde un dict (cargado desde disco).

        Tolerante a campos extra (los ignora) y a campos faltantes
        opcionales (usa los defaults del dataclass).

        Parameters
        ----------
        data : dict
            Dict con al menos los campos obligatorios del dataclass.

        Returns
        -------
        ModelMetadata
        """
        # Campos conocidos del dataclass
        known_fields = {f.name for f in dataclasses.fields(cls)}
        filtered = {k: v for k, v in data.items() if k in known_fields}
        return cls(**filtered)

    def is_fresher_than(self, other: "ModelMetadata") -> bool:
        """
        Devuelve True si este metadata es más reciente que ``other``.
        Compara por trained_at (ISO 8601).
        """
        return self.trained_at > other.trained_at

    def summary(self) -> str:
        """Resumen legible para logging."""
        return (
            f"{self.model_name} | {self.ticker} | {self.granularity} | "
            f"h={self.horizon}d | dir_acc={self.directional_acc:.4f} | "
            f"trained={self.trained_at[:16]}"
        )


# ---------------------------------------------------------------------------
# Función auxiliar: nombre de fichero
# ---------------------------------------------------------------------------


def _build_filename(
    ticker: str,
    granularity: str,
    horizon: int,
    model_name: str,
    timestamp: Optional[str] = None,
    run_tag: Optional[str] = None,
) -> str:
    """
    Construye el nombre canónico del fichero .pkl.

    Formato sin run_tag:  {ticker}_{granularity}_{horizon}d_{model_name}_{YYYYMMDD_HHMMSS}.pkl
    Formato con run_tag:  {ticker}_{granularity}_{horizon}d_{model_name}_{run_tag}_{YYYYMMDD_HHMMSS}.pkl

    El run_tag en el nombre permite que los runs 'hpo' y 'default' del mismo
    día coexistan en disco sin colisionar, lo que es necesario para el doble
    run del reentrenamiento definitivo.
    """
    if timestamp is None:
        timestamp = datetime.now(tz=timezone.utc).strftime(_TIMESTAMP_FMT)
    if run_tag:
        return f"{ticker}_{granularity}_{horizon}d_{model_name}_{run_tag}_{timestamp}.pkl"
    return f"{ticker}_{granularity}_{horizon}d_{model_name}_{timestamp}.pkl"


def _parse_filename(filename: str) -> Optional[Dict[str, str]]:
    """
    Parsea un nombre de fichero al formato canónico y extrae los campos.

    Parameters
    ----------
    filename : str
        Nombre de fichero (sin directorio). E.g.
        "SPY_daily_1d_xgboost_20260418_143022.pkl"

    Returns
    -------
    dict or None
        {"ticker", "granularity", "horizon", "model_name", "timestamp"}
        None si el nombre no sigue el formato esperado.
    """
    basename = os.path.basename(filename)
    if not basename.endswith(".pkl"):
        return None
    # Formato: ticker_granularity_Nd_modelname_YYYYMMDD_HHMMSS.pkl
    # El model_name puede contener '_' (e.g. "baseline_mean", "random_forest")
    # Parseamos desde los extremos para ser robustos al modelo con '_' en nombre.
    parts = basename[:-4].split("_")
    # Mínimo: ticker + granularity + horizonNd + model + YYYYMMDD + HHMMSS = 6 partes
    if len(parts) < 6:
        return None
    try:
        # Los últimos dos campos son siempre la fecha y hora
        timestamp = f"{parts[-2]}_{parts[-1]}"
        # El campo horizon tiene formato "Nd" (e.g. "1d", "21d")
        # Buscarlo desde el inicio
        horizon_idx = next(
            (i for i, p in enumerate(parts) if p.endswith("d") and p[:-1].isdigit()),
            None,
        )
        if horizon_idx is None:
            return None
        ticker = parts[0]
        granularity = parts[1]
        horizon = parts[horizon_idx][:-1]  # quitar la 'd'
        model_name = "_".join(parts[horizon_idx + 1 : -2])
        return {
            "ticker": ticker,
            "granularity": granularity,
            "horizon": horizon,
            "model_name": model_name,
            "timestamp": timestamp,
        }
    except (IndexError, ValueError):
        return None


# ---------------------------------------------------------------------------
# save_model
# ---------------------------------------------------------------------------


def save_model(
    model: BaseForecaster,
    metadata: ModelMetadata,
    model_dir: str = DEFAULT_MODEL_DIR,
) -> str:
    """
    Serializa el modelo entrenado junto con su metadata a disco.

    El payload en disco tiene la misma estructura que ml_contract.save_model()
    para máxima compatibilidad:
        {"model": <BaseForecaster>, "metadata": <dict>}

    El campo "metadata" es ModelMetadata.to_dict() para que load_model()
    pueda reconstruir el dataclass tipado.

    Parameters
    ----------
    model : BaseForecaster
        Modelo entrenado (fit() ya llamado).
    metadata : ModelMetadata
        Dataclass con todos los campos obligatorios.
        El campo model_path se rellena automáticamente con la ruta final.
    model_dir : str
        Directorio base donde guardar los ficheros.
        Se crea si no existe.

    Returns
    -------
    str
        Ruta completa al fichero serializado.

    Raises
    ------
    ValueError
        Si el modelo no ha sido entrenado (_is_fitted = False).
    OSError
        Si no se puede escribir en model_dir.

    Notes
    -----
    El timestamp en el nombre de fichero es UTC para evitar
    ambigüedades con cambios de horario de verano/invierno.
    """
    if not getattr(model, "_is_fitted", False):
        raise ValueError(
            f"save_model(): el modelo '{metadata.model_name}' no ha sido "
            "entrenado. Llama a fit() antes de guardar."
        )

    # Crear directorio si no existe
    os.makedirs(model_dir, exist_ok=True)

    # Construir nombre de fichero
    timestamp = datetime.now(tz=timezone.utc).strftime(_TIMESTAMP_FMT)
    filename = _build_filename(
        ticker=metadata.ticker,
        granularity=metadata.granularity,
        horizon=metadata.horizon,
        model_name=metadata.model_name,
        timestamp=timestamp,
        run_tag=metadata.run_tag,
    )
    filepath = os.path.join(model_dir, filename)

    # M1: NO sobrescribir metadata.trained_at — respetar el timestamp
    # capturado por el caller al inicio del entrenamiento. Si el LSTM tarda
    # 5 minutos, trained_at refleja cuándo empezó, no cuándo terminó de guardar.
    # Solo actualizamos model_path, que no existe hasta este momento.
    metadata.model_path = filepath

    # Payload compatible con ml_contract.load_model()
    payload = {
        "model": model,
        "metadata": metadata.to_dict(),
        # Campo extra para identificar que fue serializado por esta capa
        "_serializer": "data_pipeline.ml.serialization",
        "_version": "1.0",
    }

    joblib.dump(payload, filepath, compress=3)

    logger.info(
        "Modelo guardado: %s (model=%s, ticker=%s, granularity=%s, "
        "horizon=%dd, dir_acc=%.4f, n_train=%d)",
        filepath,
        metadata.model_name,
        metadata.ticker,
        metadata.granularity,
        metadata.horizon,
        metadata.directional_acc,
        metadata.n_train_samples,
    )

    return filepath


# ---------------------------------------------------------------------------
# load_model
# ---------------------------------------------------------------------------


def load_model(model_path: str) -> Tuple[BaseForecaster, ModelMetadata]:
    """
    Carga un modelo y su metadata desde disco.

    Compatible con ficheros generados tanto por esta capa como por
    ml_contract.save_model() (la metadata se convierte al dataclass).

    Parameters
    ----------
    model_path : str
        Ruta completa al fichero .pkl.

    Returns
    -------
    (model, metadata) : Tuple[BaseForecaster, ModelMetadata]
        El modelo listo para predict() y el dataclass de metadata.

    Raises
    ------
    FileNotFoundError
        Si el fichero no existe en la ruta indicada.
    ValueError
        Si el fichero no contiene "model" y "metadata".
    TypeError
        Si el objeto cargado no es una instancia de BaseForecaster.
    """
    if not os.path.exists(model_path):
        raise FileNotFoundError(
            f"load_model(): fichero no encontrado: '{model_path}'"
        )

    payload = joblib.load(model_path)
    model, metadata = _validate_payload(payload, source=model_path)

    logger.info(
        "Modelo cargado: %s | %s",
        model_path,
        metadata.summary(),
    )

    return model, metadata


def _validate_payload(payload: Any, source: str) -> Tuple[BaseForecaster, ModelMetadata]:
    """
    Valida y reconstruye (model, metadata) a partir de un payload ya
    deserializado por joblib, sea cual sea el origen (disco o BD).

    Compartida por load_model() y load_model_from_bytes() para que ambas
    rutas de carga apliquen exactamente las mismas comprobaciones.
    """
    if not isinstance(payload, dict):
        raise ValueError(
            f"load_model(): '{source}' no contiene un dict. "
            f"Tipo encontrado: {type(payload).__name__}"
        )

    missing = [k for k in ("model", "metadata") if k not in payload]
    if missing:
        raise ValueError(
            f"load_model(): payload sin claves obligatorias: {missing}. "
            f"Claves presentes: {list(payload.keys())}"
        )

    model = payload["model"]
    metadata_raw = payload["metadata"]

    # Validar que el modelo es un BaseForecaster
    if not isinstance(model, BaseForecaster):
        raise TypeError(
            f"load_model(): el objeto cargado no es BaseForecaster. "
            f"Tipo: {type(model).__name__}. "
            "Puede que el fichero haya sido generado por ml_contract.save_model() "
            "con un modelo sklearn nativo. Usa ml_contract.load_model() en ese caso."
        )

    # Reconstruir ModelMetadata desde dict (tolerante a campos extra)
    if isinstance(metadata_raw, dict):
        metadata = ModelMetadata.from_dict(metadata_raw)
    elif isinstance(metadata_raw, ModelMetadata):
        metadata = metadata_raw
    else:
        raise TypeError(
            f"load_model(): metadata de tipo inesperado: {type(metadata_raw).__name__}"
        )

    return model, metadata


def load_model_from_bytes(data: bytes) -> Tuple[BaseForecaster, ModelMetadata]:
    """
    Carga un modelo y su metadata desde un buffer de bytes en memoria
    (el payload joblib almacenado en model_artifacts.artifact), sin tocar
    disco. Misma validación que load_model(); joblib.load() acepta
    directamente un file-like object.
    """
    payload = joblib.load(io.BytesIO(data))
    model, metadata = _validate_payload(payload, source="<bytes>")

    logger.info("Modelo cargado desde bytes (BD) | %s", metadata.summary())

    return model, metadata


# ---------------------------------------------------------------------------
# get_best_model
# ---------------------------------------------------------------------------


def _run_tag_priority(run_tag: Optional[str]) -> int:
    """Prioridad de run_tag: hpo > default > legacy(None).

    NO decide qué pkl se sirve por sí sola — desde el reentreno mensual la
    frescura (trained_at) manda. Esta prioridad solo se usa como desempate
    cuando dos runs del mismo modelo comparten trained_at exacto (ver
    get_best_model()).
    """
    if run_tag == "hpo":
        return 2
    if run_tag == "default":
        return 1
    return 0  # None / legacy


def get_best_model(
    ticker: str,
    granularity: str,
    horizon: int,
    model_name: Optional[str] = None,
    model_dir: str = DEFAULT_MODEL_DIR,
    min_directional_acc: float = 0.0,
    task_type: Optional[str] = None,
    run_tag: Optional[str] = None,
) -> Tuple[BaseForecaster, ModelMetadata]:
    """
    Carga el mejor modelo disponible para los criterios dados.

    Política de selección (anti cherry-pick):
    - Si ``run_tag`` se especifica: solo se consideran pkls con ese run_tag.
    - Si ``model_name`` se especifica: entre todos los pkls de ese modelo
      se elige el de trained_at más reciente. run_tag (hpo > default >
      legacy) solo desempata a igualdad EXACTA de trained_at. Nunca se
      rankean hpo vs default por métrica OOS (eso sería cherry-pick
      prohibido) — el criterio es temporal, no de rendimiento: un
      reentreno nuevo con run_tag='default' gana a un 'hpo' de un
      reentreno anterior precisamente porque es más reciente, nunca
      porque su oos_sharpe sea mejor o peor.
    - Si ``model_name=None``: primero se deduplica por model_name usando
      esa misma política de frescura; luego se elige el mejor modelo por
      oos_sharpe. Esto garantiza que se comparan modelos distintos
      (xgboost vs ridge), nunca dos runs del mismo modelo.

    NOTA sobre trained_at: es el timestamp del INICIO del entrenamiento, no
    el de su finalización ni el de guardado en disco (ver corrección M1 del
    informe de auditoría — save_model() nunca lo sobrescribe). Dos runs
    lanzados el mismo día se ordenan por cuándo EMPEZARON, no por cuándo
    terminaron: un run largo (p.ej. GRU con HPO, >2h) puede empezar antes
    que otro más corto y aun así perder el desempate de frescura frente a él
    aunque termine después. Evidencia: run id=540 con trained_at=18:34 y
    .pkl con timestamp 20:52 en el nombre — 138 min de diferencia. Con
    cadencia mensual esto es inocuo (los runs del mismo mes no compiten
    entre sí en la práctica), pero es la semántica real de la comparación.

    Parameters
    ----------
    ticker : str
        Activo financiero. E.g. "SPY".
    granularity : str
        "daily" | "weekly" | "monthly".
    horizon : int
        Períodos de predicción. E.g. 1, 5, 21.
    model_name : str or None
        Si None, selecciona el mejor modelo por oos_sharpe entre todos
        los modelos disponibles para ese ticker/granularity/horizon.
        Si especificado, carga el run desplegado de ese modelo.
    model_dir : str
        Directorio donde buscar los ficheros .pkl.
    min_directional_acc : float
        Umbral mínimo de directional_acc para considerar un modelo.
        Default 0.0 (sin filtro).
    task_type : str or None
        Si se especifica ("regression" | "classification"), filtra los
        candidatos por ese task_type. None = sin filtro.
    run_tag : str or None
        Si se especifica ("hpo" | "default"), filtra a pkls con ese
        run_tag exacto. None = acepta todos y aplica política de prioridad.

    Returns
    -------
    (model, metadata) : Tuple[BaseForecaster, ModelMetadata]

    Raises
    ------
    FileNotFoundError
        Si no hay modelos disponibles que cumplan los criterios.
    ValueError
        Si todos los modelos encontrados están por debajo del umbral.
    """
    if not os.path.isdir(model_dir):
        raise FileNotFoundError(
            f"get_best_model(): directorio de modelos no encontrado: '{model_dir}'"
        )

    # ── Construir patrón de búsqueda ────────────────────────────────── #
    if model_name is not None:
        pattern = os.path.join(
            model_dir,
            f"{ticker}_{granularity}_{horizon}d_{model_name}_*.pkl",
        )
    else:
        pattern = os.path.join(
            model_dir,
            f"{ticker}_{granularity}_{horizon}d_*.pkl",
        )

    candidates = sorted(glob.glob(pattern))

    if not candidates:
        raise FileNotFoundError(
            f"get_best_model(): no se encontraron modelos para "
            f"ticker='{ticker}', granularity='{granularity}', "
            f"horizon={horizon}d, model_name='{model_name}'. "
            f"Directorio buscado: '{model_dir}'. "
            f"Patrón glob: '{pattern}'"
        )

    logger.info(
        "get_best_model(): %d candidatos para ticker=%s, granularity=%s, "
        "horizon=%dd, model_name=%s.",
        len(candidates),
        ticker,
        granularity,
        horizon,
        model_name or "cualquiera",
    )

    # ── Cargar y filtrar candidatos ─────────────────────────────────── #
    # Estructura: per_model_best[model_name] = (model, metadata, primary_score)
    # Usada para deduplicar runs hpo/default del mismo modelo antes de rankear.
    per_model_best: Dict[str, Tuple[BaseForecaster, ModelMetadata, float]] = {}
    errors: List[str] = []

    for path in candidates:
        try:
            model, metadata = load_model(path)
        except Exception as exc:
            errors.append(f"{path}: {exc}")
            logger.warning("get_best_model(): error al cargar '%s': %s", path, exc)
            continue

        # Filtro de ticker/granularity/horizon en metadata (doble validación)
        if (
            metadata.ticker != ticker
            or metadata.granularity != granularity
            or metadata.horizon != horizon
        ):
            logger.debug(
                "get_best_model(): '%s' descartado por metadata mismatch "
                "(ticker=%s, gran=%s, hor=%d).",
                path,
                metadata.ticker,
                metadata.granularity,
                metadata.horizon,
            )
            continue

        # Filtro de model_name si se especificó
        if model_name is not None and metadata.model_name != model_name:
            continue

        # Filtro de run_tag exacto si se especificó
        if run_tag is not None and metadata.run_tag != run_tag:
            continue

        # Filtro de task_type si se especificó
        if task_type is not None and metadata.task_type != task_type:
            continue

        # Filtro de umbral mínimo
        if metadata.directional_acc < min_directional_acc:
            logger.debug(
                "get_best_model(): '%s' descartado por dir_acc=%.4f < umbral=%.4f.",
                path,
                metadata.directional_acc,
                min_directional_acc,
            )
            continue

        primary_score: float = (
            metadata.oos_sharpe
            if metadata.oos_sharpe is not None
            else metadata.directional_acc - 1.0  # penalización para legacy
        )

        mname = metadata.model_name
        if mname not in per_model_best:
            per_model_best[mname] = (model, metadata, primary_score)
        else:
            _, existing_meta, _ = per_model_best[mname]
            # Política anti cherry-pick: la frescura manda. trained_at decide
            # primero; run_tag (hpo > default > legacy) solo desempata a
            # igualdad EXACTA de trained_at. Nunca se usa la métrica OOS para
            # elegir entre runs del mismo modelo — eso sería cherry-pick
            # prohibido — y el criterio nuevo tampoco lo es: es temporal, no
            # de rendimiento (ver docstring de get_best_model()).
            if metadata.is_fresher_than(existing_meta) or (
                metadata.trained_at == existing_meta.trained_at
                and _run_tag_priority(metadata.run_tag) > _run_tag_priority(existing_meta.run_tag)
            ):
                per_model_best[mname] = (model, metadata, primary_score)

    if not per_model_best:
        if errors:
            raise FileNotFoundError(
                f"get_best_model(): ningún modelo válido encontrado. "
                f"Errores de carga: {errors}"
            )
        raise ValueError(
            f"get_best_model(): todos los modelos encontrados están por debajo "
            f"del umbral min_directional_acc={min_directional_acc:.4f} o no "
            f"coinciden con los criterios de búsqueda."
        )

    # ── Selección final ─────────────────────────────────────────────── #
    # Si model_name especificado: solo hay una entrada en per_model_best.
    # Si model_name=None: elegir el mejor modelo por oos_sharpe entre los
    # representantes (uno por model_name) — sin comparar hpo vs default.
    best_model: Optional[BaseForecaster] = None
    best_metadata: Optional[ModelMetadata] = None
    best_primary: float = -1e9

    for m, meta, score in per_model_best.values():
        is_better = score > best_primary or (
            score == best_primary
            and best_metadata is not None
            and meta.is_fresher_than(best_metadata)
        )
        if is_better:
            best_model = m
            best_metadata = meta
            best_primary = score

    logger.info(
        "Mejor modelo seleccionado: %s (run_tag=%s, oos_sharpe=%s, "
        "dir_acc=%.4f, path=%s)",
        best_metadata.summary(),
        best_metadata.run_tag or "legacy",
        f"{best_metadata.oos_sharpe:.4f}" if best_metadata.oos_sharpe is not None else "N/A",
        best_metadata.directional_acc,
        best_metadata.model_path,
    )

    return best_model, best_metadata


# ---------------------------------------------------------------------------
# list_available_models — utilidad para la API
# ---------------------------------------------------------------------------


def list_available_models(
    ticker: Optional[str] = None,
    granularity: Optional[str] = None,
    horizon: Optional[int] = None,
    model_dir: str = DEFAULT_MODEL_DIR,
) -> List[ModelMetadata]:
    """
    Lista todos los modelos serializados disponibles en model_dir.

    Útil para GET /api/v1/models/performance: devuelve la tabla
    comparativa de métricas OOS de todos los modelos disponibles.

    Parameters
    ----------
    ticker : str or None
        Filtro por ticker. None = todos.
    granularity : str or None
        Filtro por granularidad. None = todas.
    horizon : int or None
        Filtro por horizonte. None = todos.
    model_dir : str
        Directorio de búsqueda.

    Returns
    -------
    list of ModelMetadata
        Ordenados por directional_acc descendente.
        Lista vacía si no hay modelos disponibles.
    """
    if not os.path.isdir(model_dir):
        logger.warning(
            "list_available_models(): directorio '%s' no existe.", model_dir
        )
        return []

    pattern = os.path.join(model_dir, "*.pkl")
    all_files = glob.glob(pattern)

    results: List[ModelMetadata] = []
    seen_paths: set = set()

    for path in all_files:
        if path in seen_paths:
            continue
        seen_paths.add(path)

        try:
            _model, metadata = load_model(path)
        except Exception as exc:
            logger.debug(
                "list_available_models(): error al cargar '%s': %s", path, exc
            )
            continue

        # Aplicar filtros
        if ticker is not None and metadata.ticker != ticker:
            continue
        if granularity is not None and metadata.granularity != granularity:
            continue
        if horizon is not None and metadata.horizon != horizon:
            continue

        results.append(metadata)

    # Ordenar por directional_acc descendente, luego por trained_at descendente
    results.sort(
        key=lambda m: (m.directional_acc, m.trained_at),
        reverse=True,
    )

    logger.info(
        "list_available_models(): %d modelos encontrados en '%s'.",
        len(results),
        model_dir,
    )

    return results


# ---------------------------------------------------------------------------
# Persistencia del artifact en BD (model_artifacts, migración 034)
# ---------------------------------------------------------------------------
#
# El disco del worker (donde save_model() escribe el .pkl) no es accesible
# desde el droplet que sirve /api/v1/predictions/model en producción. La BD
# es la fuente de verdad compartida: el mismo payload joblib que se escribe
# a disco se guarda además como bytea en model_artifacts, ligado 1:1 al
# model_run vía FK UNIQUE. El disco sigue siendo el destino primario de
# save_model() — esto es una copia adicional, no un reemplazo.


def store_model_artifact(db_url: str, model_run_id: int, model_path: str) -> int:
    """
    Lee el .pkl ya escrito por save_model() en `model_path` y lo persiste
    en model_artifacts, ligado a `model_run_id`.

    Idempotente: ON CONFLICT (model_run_id) DO UPDATE, para que reintentar
    tras un fallo parcial no lance IntegrityError.

    Returns
    -------
    int
        Tamaño en bytes del artifact almacenado.

    Raises
    ------
    FileNotFoundError
        Si `model_path` no existe.
    """
    from sqlalchemy import create_engine, text  # noqa: PLC0415

    if not os.path.exists(model_path):
        raise FileNotFoundError(
            f"store_model_artifact(): fichero no encontrado: '{model_path}'"
        )

    with open(model_path, "rb") as f:
        artifact_bytes = f.read()
    size_bytes = len(artifact_bytes)

    engine = create_engine(db_url)
    with engine.begin() as conn:
        conn.execute(
            text(
                """
                INSERT INTO model_artifacts (model_run_id, artifact, size_bytes)
                VALUES (:model_run_id, :artifact, :size_bytes)
                ON CONFLICT (model_run_id) DO UPDATE SET
                    artifact    = EXCLUDED.artifact,
                    size_bytes  = EXCLUDED.size_bytes,
                    created_at  = now()
                """
            ),
            {
                "model_run_id": model_run_id,
                "artifact": artifact_bytes,
                "size_bytes": size_bytes,
            },
        )
    engine.dispose()

    logger.info(
        "model_artifacts: artifact almacenado para model_run_id=%d (%d bytes, origen=%s).",
        model_run_id,
        size_bytes,
        model_path,
    )

    return size_bytes


# ---------------------------------------------------------------------------
# Persistencia de los inputs del DSR (dsr_inputs, migración 036)
# ---------------------------------------------------------------------------
#
# Los 6 agregados que definen el Deflated Sharpe Ratio de un model_run
# (sr_obs_annualized, sr_std_across_trials_annualized, skewness, kurtosis,
# t_obs, n_trials — parámetros de metrics_sharpe.dsr_from_annualized) se
# persisten aquí para auditabilidad y recomputación, ligados 1:1 al
# model_run vía FK UNIQUE. Ambos pipelines que calculan DSR (hpo.py y el
# caso B del worker, ver run_job_worker.py::_handle_retrain_from_optimize)
# llaman a este helper.


def persist_dsr_inputs(
    db_url: str,
    model_run_id: int,
    inputs: Dict[str, Any],
    source: str,
    source_optimize_job_id: Optional[int] = None,
) -> None:
    """
    Inserta o actualiza la fila de dsr_inputs para `model_run_id`.

    Idempotente: ON CONFLICT (model_run_id) DO UPDATE, para que reentrenar
    el mismo model_run (mismo ticker/model_name/granularity/horizon/
    trained_at, ver ON CONFLICT de _register_model_run) actualice la fila
    en lugar de duplicarla.

    Parameters
    ----------
    inputs : dict
        Debe contener las 6 claves: sr_obs_annualized,
        sr_std_across_trials_annualized, skewness, kurtosis, t_obs,
        n_trials.
    source : str
        'hpo' (hpo.py, dentro del propio entrenamiento) o 'optimize_job'
        (caso B, heredado de un job 'optimize' — ver
        source_optimize_job_id).
    source_optimize_job_id : int, opcional
        FK al job 'optimize' del que se heredaron los inputs. Solo
        aplica cuando source='optimize_job'.
    """
    from sqlalchemy import create_engine, text  # noqa: PLC0415

    engine = create_engine(db_url)
    with engine.begin() as conn:
        conn.execute(
            text(
                """
                INSERT INTO dsr_inputs (
                    model_run_id, sr_obs_annualized,
                    sr_std_across_trials_annualized, skewness, kurtosis,
                    t_obs, n_trials, source, source_optimize_job_id
                ) VALUES (
                    :model_run_id, :sr_obs_annualized,
                    :sr_std_across_trials_annualized, :skewness, :kurtosis,
                    :t_obs, :n_trials, :source, :source_optimize_job_id
                )
                ON CONFLICT (model_run_id) DO UPDATE SET
                    sr_obs_annualized                = EXCLUDED.sr_obs_annualized,
                    sr_std_across_trials_annualized   = EXCLUDED.sr_std_across_trials_annualized,
                    skewness                          = EXCLUDED.skewness,
                    kurtosis                           = EXCLUDED.kurtosis,
                    t_obs                              = EXCLUDED.t_obs,
                    n_trials                            = EXCLUDED.n_trials,
                    source                              = EXCLUDED.source,
                    source_optimize_job_id              = EXCLUDED.source_optimize_job_id
                """
            ),
            {
                "model_run_id": model_run_id,
                "sr_obs_annualized": inputs["sr_obs_annualized"],
                "sr_std_across_trials_annualized": inputs["sr_std_across_trials_annualized"],
                "skewness": inputs["skewness"],
                "kurtosis": inputs["kurtosis"],
                "t_obs": inputs["t_obs"],
                "n_trials": inputs["n_trials"],
                "source": source,
                "source_optimize_job_id": source_optimize_job_id,
            },
        )
    engine.dispose()

    logger.info(
        "dsr_inputs: fila persistida para model_run_id=%d (source=%s, source_optimize_job_id=%s).",
        model_run_id,
        source,
        source_optimize_job_id,
    )


def get_model_run(db_url: str, model_run_id: int) -> Optional[Dict[str, Any]]:
    """
    Lee una fila de model_runs por id. None si no existe.

    Usado por el endpoint de predicción (api/routers/predictions.py) para
    resolver ownership (owner_user_id) y metadata de presentación
    (optuna_dsr, source_optimize_job_id) antes de cargar el artifact.
    """
    from sqlalchemy import create_engine, text  # noqa: PLC0415

    engine = create_engine(db_url)
    with engine.connect() as conn:
        row = (
            conn.execute(
                text(
                    """
                    SELECT id, ticker, model_name, granularity, horizon, task_type,
                           owner_user_id, source_optimize_job_id, optuna_dsr,
                           oos_sharpe, directional_acc, trained_at
                    FROM model_runs
                    WHERE id = :model_run_id
                    """
                ),
                {"model_run_id": model_run_id},
            )
            .mappings()
            .first()
        )
    engine.dispose()
    return dict(row) if row else None


def load_model_artifact(
    db_url: str, model_run_id: int
) -> Optional[Tuple[BaseForecaster, ModelMetadata]]:
    """
    Carga (model, metadata) desde model_artifacts para `model_run_id`,
    sin tocar disco. None si no hay artifact almacenado para ese model_run
    (p.ej. model_runs públicos anteriores a la migración 034).
    """
    from sqlalchemy import create_engine, text  # noqa: PLC0415

    engine = create_engine(db_url)
    with engine.connect() as conn:
        row = (
            conn.execute(
                text(
                    "SELECT artifact FROM model_artifacts WHERE model_run_id = :model_run_id"
                ),
                {"model_run_id": model_run_id},
            )
            .mappings()
            .first()
        )
    engine.dispose()

    if row is None:
        return None

    artifact_bytes = bytes(row["artifact"])
    return load_model_from_bytes(artifact_bytes)
