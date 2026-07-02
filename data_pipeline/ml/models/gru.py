"""
data_pipeline/ml/models/gru.py
================================
GRU (Gated Recurrent Unit) con PyTorch para predicción de retornos.

JUSTIFICACIÓN DEL MODELO (para la memoria del TFG):
  GRU es una variante simplificada del LSTM que reemplaza las cuatro
  puertas (olvidar, entrada, celda, salida) por dos puertas (actualización
  y reinicio). Esta reducción estructural produce:
    - ~25% menos parámetros que LSTM con la misma arquitectura.
    - Entrenamiento más rápido (mismo hardware, mismas épocas).
    - Gradients menos propensos a desvanecerse en secuencias largas.
  La comparativa LSTM vs GRU en el TFG cuantifica este trade-off
  eficiencia/capacidad expresiva en datos financieros del S&P500.

DIFERENCIA FUNDAMENTAL CON LSTM:
  LSTM: 4 matrices por capa → 4*(input_size*hidden + hidden^2 + 2*hidden)
  GRU:  3 matrices por capa → 3*(input_size*hidden + hidden^2 + 2*hidden)
  La puerta de actualización de GRU combina las puertas de olvidar y entrada
  de LSTM. El estado de celda explícito de LSTM desaparece en GRU.

EARLY STOPPING (diferencia con LSTMForecast):
  GRU implementa early stopping con patience=10 épocas:
    - 85% del dataset de secuencias como train, 15% como validación interna.
    - Si la loss de validación no mejora en 10 épocas consecutivas, para.
    - Restaura los pesos del mejor epoch (menor val_loss).
    - Si hay < 10 muestras de validación, omite early stopping y entrena
      durante todas las épocas (fallback gracioso para folds pequeños).

ARQUITECTURA (igual que LSTMForecast para comparabilidad):
  Input → GRU(hidden_size, num_layers, dropout) → Linear(1) → output

NORMALIZACIÓN INTERNA:
  Idéntica a LSTMForecast (corrección C1): StandardScaler fiteado
  exclusivamente sobre X_train dentro de fit(). Ver lstm.py.

SERIALIZACIÓN:
  Idéntica a LSTMForecast (M3): guarda state_dict de PyTorch, no el
  módulo completo. __setstate__ reconstruye la arquitectura y carga pesos.
"""

from __future__ import annotations

import copy
import logging
from typing import Any, Dict, Iterator, List, Optional, Tuple

import numpy as np
import pandas as pd

from data_pipeline.ml.models.base import BaseForecaster

logger = logging.getLogger(__name__)

# Fracción del dataset de secuencias reservada para early stopping
_ES_VAL_FRAC: float = 0.15
# Número de épocas sin mejora antes de detener el entrenamiento
_ES_PATIENCE: int = 10
# Mínimo de muestras de validación para activar early stopping
_ES_MIN_VAL_SAMPLES: int = 5


# ============================================================================ #
# Importaciones diferidas de PyTorch                                           #
# ============================================================================ #

def _import_torch() -> Any:
    try:
        import torch  # noqa: PLC0415
        return torch
    except (ImportError, OSError) as exc:
        raise ImportError(
            "PyTorch no está disponible en este entorno. "
            "Instala con: pip install torch. "
            f"Error original: {exc}"
        ) from exc


def _import_torch_nn() -> Any:
    torch = _import_torch()
    return torch.nn


# ============================================================================ #
# Definición de la red GRU (módulo PyTorch)                                   #
# ============================================================================ #


class _GRUNet:
    """
    Red neuronal GRU construida dinámicamente para evitar imports a nivel
    de módulo (permite importar gru.py sin PyTorch instalado).
    """

    @staticmethod
    def build(
        input_size: int,
        hidden_size: int,
        num_layers: int,
        dropout: float,
        task_type: str,
    ) -> Any:
        """
        Construye y devuelve el módulo nn.Module.

        Parameters
        ----------
        input_size : int
        hidden_size : int
        num_layers : int
        dropout : float
        task_type : str  "regression" | "classification"

        Returns
        -------
        nn.Module
        """
        nn = _import_torch_nn()

        class GRUNetwork(nn.Module):
            def __init__(self) -> None:
                super().__init__()
                effective_dropout = dropout if num_layers > 1 else 0.0
                self.gru = nn.GRU(
                    input_size=input_size,
                    hidden_size=hidden_size,
                    num_layers=num_layers,
                    dropout=effective_dropout,
                    batch_first=True,  # (batch, seq, features)
                )
                self.dropout = nn.Dropout(dropout)
                self.fc = nn.Linear(hidden_size, 1)
                self._task_type = task_type

            def forward(self, x: Any) -> Any:
                # x: (batch_size, lookback, input_size)
                out, _ = self.gru(x)
                # Último step temporal (many-to-one) — igual que LSTM
                out = out[:, -1, :]          # (batch_size, hidden_size)
                out = self.dropout(out)
                out = self.fc(out)           # (batch_size, 1)
                out = out.squeeze(-1)        # (batch_size,) — logits crudos
                return out

        return GRUNetwork()


# ============================================================================ #
# GRUForecast                                                                  #
# ============================================================================ #


class GRUForecast(BaseForecaster):
    """
    GRU con PyTorch. Diseño secuencial sobre ventana de lookback días.

    Más eficiente que LSTM (~25% menos parámetros) gracias a sus dos
    puertas (actualización + reinicio) frente a las cuatro de LSTM.
    Arquitectura y API idénticas a LSTMForecast para comparabilidad directa.

    Parámetros
    ----------
    task_type : str, default="regression"
        "regression"     → MSELoss + salida lineal.
        "classification" → BCEWithLogitsLoss; predict() aplica sigmoid post-hoc.
    lookback : int, default=20
        Días de historia en cada predicción.
    hidden_size : int, default=64
        Neuronas en la capa GRU.
    num_layers : int, default=2
        Capas GRU apiladas.
    dropout : float, default=0.2
        Regularización. Ignorada si num_layers=1.
    epochs : int, default=50
        Épocas máximas (early stopping puede reducirlas).
    patience : int, default=10
        Épocas sin mejora antes de early stopping.
    batch_size : int, default=32
    lr : float, default=1e-3
        Learning rate Adam.
    device : str, default="cpu"
    """

    model_name: str = "gru"
    task_type: str = "regression"
    requires_sequences: bool = True   # igual que LSTM

    def __init__(
        self,
        task_type: str = "regression",
        lookback: int = 20,
        hidden_size: int = 64,
        num_layers: int = 2,
        dropout: float = 0.2,
        epochs: int = 50,
        patience: int = 10,
        batch_size: int = 32,
        lr: float = 1e-3,
        device: str = "cpu",
    ) -> None:
        if task_type not in ("regression", "classification"):
            raise ValueError(
                f"task_type='{task_type}' inválido. "
                "Opciones: 'regression', 'classification'."
            )
        self.task_type = task_type
        self.lookback = lookback
        self.hidden_size = hidden_size
        self.num_layers = num_layers
        self.dropout = dropout
        self.epochs = epochs
        self.patience = patience
        self.batch_size = batch_size
        self.lr = lr
        self.device = device

        self._network: Optional[Any] = None    # nn.Module
        self._feature_names: Optional[list] = None
        self._input_size: Optional[int] = None
        self._scaler: Optional[Any] = None     # StandardScaler
        self._is_fitted: bool = False
        self._actual_epochs: int = 0           # épocas realmente ejecutadas

    # ------------------------------------------------------------------ #
    # Interfaz BaseForecaster                                             #
    # ------------------------------------------------------------------ #

    def fit(self, X: pd.DataFrame, y: pd.Series) -> None:
        """
        Entrena la red GRU con early stopping sobre los datos de entrenamiento.

        Flujo:
          1. Validar parámetros.
          2. StandardScaler sobre X_train (C1 — sin data leakage).
          3. Construir secuencias (lookback días).
          4. Split 85%/15% para early stopping (temporal, sin shuffle).
          5. Entrenar con Adam + MSELoss | BCEWithLogitsLoss.
          6. Early stopping con patience=10 épocas.
          7. Restaurar mejor state_dict (menor val_loss).
        """
        from sklearn.preprocessing import StandardScaler  # noqa: PLC0415

        torch = _import_torch()
        nn = _import_torch_nn()

        # ── Validación de parámetros ─────────────────────────────────── #
        if self.lookback < 1:
            raise ValueError(f"GRUForecast: lookback={self.lookback} debe ser >= 1.")
        if self.hidden_size < 1:
            raise ValueError(f"GRUForecast: hidden_size={self.hidden_size} debe ser >= 1.")
        if self.num_layers < 1:
            raise ValueError(f"GRUForecast: num_layers={self.num_layers} debe ser >= 1.")
        if not (0.0 <= self.dropout < 1.0):
            raise ValueError(f"GRUForecast: dropout={self.dropout} debe estar en [0.0, 1.0).")
        if self.epochs < 1:
            raise ValueError(f"GRUForecast: epochs={self.epochs} debe ser >= 1.")
        if self.patience < 1:
            raise ValueError(f"GRUForecast: patience={self.patience} debe ser >= 1.")
        if self.batch_size < 1:
            raise ValueError(f"GRUForecast: batch_size={self.batch_size} debe ser >= 1.")
        if self.lr <= 0.0:
            raise ValueError(f"GRUForecast: lr={self.lr} debe ser > 0.")

        n_samples, n_features = X.shape
        if n_samples <= self.lookback:
            raise ValueError(
                f"GRUForecast: n_samples={n_samples} debe ser "
                f"> lookback={self.lookback}."
            )

        self._feature_names = list(X.columns)
        self._input_size = n_features
        device = torch.device(self.device)

        # ── C1 + Fix: StandardScaler excluye columnas _available ─────── #
        # Espejo exacto de LSTMForecast.fit() (Fix 3 Frente C).
        # Las flags _available son {0.0, 1.0} y no deben escalarse.
        feature_names = list(X.columns)
        self._value_col_indices = np.array(
            [i for i, c in enumerate(feature_names) if not c.endswith("_available")],
            dtype=np.intp,
        )

        X_arr = X.values.astype(np.float32)
        self._scaler = StandardScaler()

        if len(self._value_col_indices) < n_features:
            X_scaled = X_arr.copy()
            X_scaled[:, self._value_col_indices] = self._scaler.fit_transform(
                X_arr[:, self._value_col_indices]
            )
        else:
            X_scaled = self._scaler.fit_transform(X_arr)

        y_arr = y.values.astype(np.float32)
        X_seq, y_seq = self._make_sequences(X_scaled, y_arr)
        n_seq = len(y_seq)

        # ── Construir red ─────────────────────────────────────────────── #
        self._network = _GRUNet.build(
            input_size=n_features,
            hidden_size=self.hidden_size,
            num_layers=self.num_layers,
            dropout=self.dropout,
            task_type=self.task_type,
        ).to(device)

        # ── Loss y optimizador ────────────────────────────────────────── #
        if self.task_type == "regression":
            criterion = nn.MSELoss()
        else:
            criterion = nn.BCEWithLogitsLoss()

        optimizer = torch.optim.Adam(self._network.parameters(), lr=self.lr)

        # ── Split para early stopping (temporal — sin shuffle) ────────── #
        n_val_seq = max(1, int(n_seq * _ES_VAL_FRAC))
        n_train_seq = n_seq - n_val_seq
        use_early_stopping = (n_train_seq >= 10 and n_val_seq >= _ES_MIN_VAL_SAMPLES)

        if use_early_stopping:
            X_tr  = torch.tensor(X_seq[:n_train_seq], dtype=torch.float32).to(device)
            y_tr  = torch.tensor(y_seq[:n_train_seq], dtype=torch.float32).to(device)
            X_val = torch.tensor(X_seq[n_train_seq:], dtype=torch.float32).to(device)
            y_val = torch.tensor(y_seq[n_train_seq:], dtype=torch.float32).to(device)
        else:
            X_tr = torch.tensor(X_seq, dtype=torch.float32).to(device)
            y_tr = torch.tensor(y_seq, dtype=torch.float32).to(device)
            X_val = y_val = None

        dataset = torch.utils.data.TensorDataset(X_tr, y_tr)
        loader = torch.utils.data.DataLoader(
            dataset,
            batch_size=self.batch_size,
            shuffle=False,
        )

        # ── Entrenamiento con early stopping ─────────────────────────── #
        best_val_loss = float("inf")
        best_state_dict: Optional[Dict[str, Any]] = None
        no_improve = 0
        stopped_epoch = self.epochs

        for epoch in range(1, self.epochs + 1):
            self._network.train()
            epoch_loss = 0.0

            for X_batch, y_batch in loader:
                optimizer.zero_grad()
                y_hat = self._network(X_batch)
                loss = criterion(y_hat, y_batch)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(
                    self._network.parameters(), max_norm=1.0
                )
                optimizer.step()
                epoch_loss += loss.item()

            # ── Early stopping check ────────────────────────────────── #
            if use_early_stopping and X_val is not None:
                self._network.eval()
                with torch.no_grad():
                    val_pred = self._network(X_val)
                    val_loss = criterion(val_pred, y_val).item()

                if val_loss < best_val_loss:
                    best_val_loss = val_loss
                    best_state_dict = copy.deepcopy(self._network.state_dict())
                    no_improve = 0
                else:
                    no_improve += 1
                    if no_improve >= self.patience:
                        stopped_epoch = epoch
                        logger.info(
                            "GRUForecast [%s]: early stopping en época %d/%d "
                            "(val_loss=%.6f, best=%.6f, patience=%d).",
                            self.task_type,
                            epoch,
                            self.epochs,
                            val_loss,
                            best_val_loss,
                            self.patience,
                        )
                        break

            if epoch % 10 == 0 or epoch == 1 or epoch == self.epochs:
                avg_loss = epoch_loss / max(len(loader), 1)
                logger.info(
                    "GRUForecast [%s] Época %d/%d — loss=%.6f",
                    self.task_type,
                    epoch,
                    self.epochs,
                    avg_loss,
                )

        # Restaurar mejores pesos si early stopping se activó
        if use_early_stopping and best_state_dict is not None:
            self._network.load_state_dict(best_state_dict)
            logger.info(
                "GRUForecast: mejores pesos restaurados (val_loss=%.6f).",
                best_val_loss,
            )

        self._actual_epochs = stopped_epoch
        self._network.eval()
        self._is_fitted = True

        n_params = self.count_parameters()
        logger.info(
            "GRUForecast entrenado: lookback=%d, hidden=%d, layers=%d, "
            "epochs_run=%d/%d, n_seq=%d, n_params=%s.",
            self.lookback,
            self.hidden_size,
            self.num_layers,
            stopped_epoch,
            self.epochs,
            len(y_seq),
            n_params,
        )

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        """
        Genera predicciones con padding de lookback-1 filas (C2).
        Idéntico a LSTMForecast.predict().
        """
        self._check_is_fitted()
        torch = _import_torch()

        device = torch.device(self.device)

        # ── C1 + Fix: aplicar scaler solo a value_cols (no _available) ── #
        X_arr = X.values.astype(np.float32)
        _vci = getattr(self, "_value_col_indices", None)
        if _vci is not None and len(_vci) < X_arr.shape[1]:
            X_scaled = X_arr.copy()
            X_scaled[:, _vci] = self._scaler.transform(X_arr[:, _vci])
        else:
            X_scaled = self._scaler.transform(X_arr)

        n_samples = len(X_arr)

        pad = np.zeros((self.lookback - 1, X_scaled.shape[1]), dtype=np.float32)
        X_padded = np.vstack([pad, X_scaled])

        preds = []
        self._network.eval()
        with torch.no_grad():
            for i in range(n_samples):
                seq = X_padded[i : i + self.lookback]
                seq_tensor = torch.tensor(seq, dtype=torch.float32)
                seq_tensor = seq_tensor.unsqueeze(0).to(device)
                logit = self._network(seq_tensor).item()
                if self.task_type == "classification":
                    import math  # noqa: PLC0415
                    preds.append(1.0 / (1.0 + math.exp(-logit)))
                else:
                    preds.append(logit)

        return np.array(preds, dtype=np.float64)

    def predict_proba(self, X: pd.DataFrame) -> Optional[np.ndarray]:
        """Solo para task_type="classification". Devuelve (n, 2)."""
        if self.task_type != "classification":
            return None
        proba_up = self.predict(X)
        return np.column_stack([1.0 - proba_up, proba_up])

    def get_params(self) -> Dict[str, Any]:
        return {
            "task_type":   self.task_type,
            "lookback":    self.lookback,
            "hidden_size": self.hidden_size,
            "num_layers":  self.num_layers,
            "dropout":     self.dropout,
            "epochs":      self.epochs,
            "patience":    self.patience,
            "batch_size":  self.batch_size,
            "lr":          self.lr,
            "device":      self.device,
        }

    def set_params(self, **params: Any) -> None:
        valid = {
            "task_type", "lookback", "hidden_size", "num_layers",
            "dropout", "epochs", "patience", "batch_size", "lr", "device",
        }
        unknown = set(params) - valid
        if unknown:
            logger.warning(
                "GRUForecast.set_params(): parámetros desconocidos ignorados: %s",
                unknown,
            )
        if "task_type" in params:
            v = str(params["task_type"])
            if v not in ("regression", "classification"):
                raise ValueError(f"task_type='{v}' inválido.")
            self.task_type = v
        if "lookback" in params:
            v = int(params["lookback"])
            if v < 1:
                raise ValueError(f"lookback={v} debe ser >= 1.")
            self.lookback = v
        if "hidden_size" in params:
            v = int(params["hidden_size"])
            if v < 1:
                raise ValueError(f"hidden_size={v} debe ser >= 1.")
            self.hidden_size = v
        if "num_layers" in params:
            v = int(params["num_layers"])
            if v < 1:
                raise ValueError(f"num_layers={v} debe ser >= 1.")
            self.num_layers = v
        if "dropout" in params:
            v = float(params["dropout"])
            if not (0.0 <= v < 1.0):
                raise ValueError(f"dropout={v} debe estar en [0.0, 1.0).")
            self.dropout = v
        if "epochs" in params:
            v = int(params["epochs"])
            if v < 1:
                raise ValueError(f"epochs={v} debe ser >= 1.")
            self.epochs = v
        if "patience" in params:
            v = int(params["patience"])
            if v < 1:
                raise ValueError(f"patience={v} debe ser >= 1.")
            self.patience = v
        if "batch_size" in params:
            v = int(params["batch_size"])
            if v < 1:
                raise ValueError(f"batch_size={v} debe ser >= 1.")
            self.batch_size = v
        if "lr" in params:
            v = float(params["lr"])
            if v <= 0.0:
                raise ValueError(f"lr={v} debe ser > 0.")
            self.lr = v
        if "device" in params:
            self.device = str(params["device"])

        self._network = None
        self._scaler = None
        self._is_fitted = False

    def count_parameters(self) -> Optional[int]:
        """
        Cuenta los parámetros entrenables del modelo GRU.

        Returns
        -------
        int or None
            Número de parámetros entrenables. None si el modelo no ha
            sido entrenado todavía (la red aún no existe).
        """
        if self._network is None:
            return None
        return int(
            sum(p.numel() for p in self._network.parameters() if p.requires_grad)
        )

    def feature_importance(self) -> Optional[Dict[str, float]]:
        """GRU no tiene feature importance nativa. Usar permutation_importance()."""
        return None

    def permutation_importance(
        self,
        X_val: pd.DataFrame,
        y_val: pd.Series,
        n_repeats: int = 5,
        random_state: int = 42,
    ) -> Dict[str, float]:
        """
        Permutation importance (Breiman 2001) para GRU.

        Idéntico a LSTMForecast.permutation_importance(). Para cada feature
        mide el empeoramiento de la métrica al permutar su columna en X_val.
        Valores normalizados a [0, 1] dividiéndolos por el máximo absoluto.

        Cita: Breiman, L. (2001). Random Forests. Machine Learning, 45(1), 5–32.

        Parameters
        ----------
        X_val : pd.DataFrame   Features de validación (mismas columnas que en fit).
        y_val : pd.Series      Target real para validación.
        n_repeats : int        Permutaciones por feature (default 5).
        random_state : int     Semilla para reproducibilidad.

        Returns
        -------
        Dict[str, float]  feature_name → importancia normalizada [0, 1].
                          Vacío si X_val está vacío o hay error.
        """
        self._check_is_fitted()

        if not isinstance(X_val, pd.DataFrame):
            raise TypeError(
                f"permutation_importance: X_val debe ser DataFrame, "
                f"recibido {type(X_val).__name__}."
            )
        if X_val.empty or len(X_val) != len(y_val):
            logger.warning(
                "GRUForecast.permutation_importance: X_val vacío o desalineado. "
                "Saltando cálculo."
            )
            return {}

        rng = np.random.RandomState(random_state)

        y_pred_base = self.predict(X_val)
        base_score  = self._compute_score(y_val.values, y_pred_base)

        importances: Dict[str, float] = {}
        for col in X_val.columns:
            original_col = X_val[col].values.copy()
            drops: List[float] = []
            for _ in range(n_repeats):
                X_perm = X_val.copy()
                shuffled = original_col.copy()
                rng.shuffle(shuffled)
                X_perm[col] = shuffled
                y_pred_perm = self.predict(X_perm)
                perm_score  = self._compute_score(y_val.values, y_pred_perm)
                drop = (perm_score - base_score
                        if self.task_type == "regression"
                        else base_score - perm_score)
                drops.append(drop)
            importances[col] = float(np.mean(drops))

        max_abs = max((abs(v) for v in importances.values()), default=1.0) or 1.0
        importances = {k: abs(v) / max_abs for k, v in importances.items()}

        logger.info(
            "GRUForecast permutation_importance: %d features, top='%s' (%.4f)",
            len(importances),
            max(importances, key=importances.get) if importances else "—",
            max(importances.values(), default=0.0),
        )
        return importances

    def _compute_score(self, y_true: np.ndarray, y_pred: np.ndarray) -> float:
        """MSE para regresión, accuracy para clasificación (interno para PI)."""
        if self.task_type == "regression":
            return float(np.mean((y_true - y_pred) ** 2))
        y_class = (y_pred > 0.5).astype(int)
        return float((y_class == y_true).mean())

    # ------------------------------------------------------------------ #
    # Helpers privados                                                    #
    # ------------------------------------------------------------------ #

    def _make_sequences(
        self,
        X_arr: np.ndarray,
        y_arr: np.ndarray,
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Idéntico a LSTMForecast._make_sequences()."""
        n = len(X_arr)
        n_seq = n - self.lookback
        n_features = X_arr.shape[1]

        X_seq = np.zeros((n_seq, self.lookback, n_features), dtype=np.float32)
        y_seq = np.zeros(n_seq, dtype=np.float32)

        for i in range(n_seq):
            X_seq[i] = X_arr[i : i + self.lookback]
            y_seq[i] = y_arr[i + self.lookback]

        return X_seq, y_seq

    def _check_is_fitted(self) -> None:
        if not self._is_fitted or self._network is None:
            raise RuntimeError(
                "GRUForecast: debes llamar a fit() antes de predict(). "
                "Si PyTorch no está disponible, instálalo con: pip install torch"
            )

    # ------------------------------------------------------------------ #
    # Serialización compatible con joblib                                 #
    # ------------------------------------------------------------------ #

    def __getstate__(self) -> Dict[str, Any]:
        """Serializa guardando solo el state_dict de PyTorch (M3)."""
        state = self.__dict__.copy()
        if self._network is not None:
            try:
                state["_network_state_dict"] = self._network.cpu().state_dict()
                state["_network"] = None
            except Exception:
                state["_network"] = None
        return state

    def __setstate__(self, state: Dict[str, Any]) -> None:
        """Restaura la red GRU desde el state_dict guardado."""
        self.__dict__.update(state)
        if (
            "_network_state_dict" in state
            and state.get("_is_fitted", False)
            and state.get("_input_size") is not None
        ):
            try:
                network = _GRUNet.build(
                    input_size=state["_input_size"],
                    hidden_size=state.get("hidden_size", 64),
                    num_layers=state.get("num_layers", 2),
                    dropout=state.get("dropout", 0.2),
                    task_type=state.get("task_type", "regression"),
                )
                network.load_state_dict(state["_network_state_dict"])
                network.eval()
                self._network = network
            except Exception as exc:
                logger.warning(
                    "GRUForecast.__setstate__: no se pudo restaurar la red. "
                    "Necesitarás reentrenar. Error: %s",
                    exc,
                )
                self._is_fitted = False
