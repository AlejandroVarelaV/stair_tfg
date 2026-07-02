"""
data_pipeline/ml/models/lstm.py
=================================
LSTM (Long Short-Term Memory) con PyTorch para predicción de retornos.

JUSTIFICACIÓN DEL MODELO (para la memoria del TFG):
  Las redes LSTM están diseñadas para capturar dependencias temporales
  de largo alcance que los modelos tabulares (Ridge, XGBoost) ignoran:
  cada predicción tiene en cuenta los últimos ``lookback`` días de
  historia, no solo el estado del día anterior (como hacen los otros).

  Hipótesis: si la volatilidad sigue patrones de persistencia (lo que
  la literatura financiera confirma con GARCH), LSTM podría capturar
  esa dinámica mejor que modelos tabulares clásicos.

DIFERENCIA FUNDAMENTAL CON LOS OTROS MODELOS:
  requires_sequences = True

  Los otros modelos reciben X[t] = features del día t (una fila).
  LSTM internamente construye X[t-lookback:t] = ventana de lookback días.
  El contrato externo (X: DataFrame, shift=1 aplicado) se mantiene igual.
  La transformación a secuencias ocurre dentro de fit() y predict().

ADVERTENCIA DE RENDIMIENTO (DT-LSTM-01):
  Walk-forward validation con LSTM es correcto pero costoso:
  con lookback=20 y epochs=50, cada fold tarda ~30-120s en CPU.
  Para el TFG con 5 folds × 5 horizontes = 25 entrenamientos de LSTM.
  RECOMENDACIÓN: usar epochs=5-10 en tests, epochs=50 en producción.
  Reentrenar solo cuando haya >20 días nuevos de datos.
  Versión futura: transfer learning (DT-LSTM-01).

ARQUITECTURA:
  Input → LSTM(hidden_size, num_layers, dropout) → Linear → output

  Para regresión:    output = 1 neurona lineal, pérdida MSE.
  Para clasificación: output = 1 neurona (logit), pérdida BCEWithLogitsLoss.
  En ambos casos se usa la salida del último step temporal (many-to-one).

NORMALIZACIÓN INTERNA (corrección C1 de auditoría):
  Un StandardScaler se fitea exclusivamente sobre X_train dentro de fit()
  y se aplica en predict() antes de construir las secuencias. Nunca se
  fitea sobre el dataset completo para evitar data leakage.
  Justificación: vol_252d (~0.05–0.40) y momentum_252d (~−0.80 a +1.20)
  tienen magnitudes muy distintas. Sin normalización las activaciones LSTM
  saturan y el gradient clipping no es suficiente para prevenir el mal
  condicionamiento de la loss.

  Corrección C1 Frente C: el scaler excluye columnas _available (banderas
  binarias {0,1} generadas por _apply_fold_imputation). Escalarlas las
  convertiría en ~[-1.1, +0.9], destruyendo su semántica de disponibilidad.

EARLY STOPPING (Frente C — alineado con GRUForecast):
  LSTM implementa early stopping con patience=10 épocas:
    - 85% del dataset de secuencias como train, 15% como validación interna.
    - Si la loss de validación no mejora en patience épocas consecutivas, para.
    - Restaura los pesos del mejor epoch (menor val_loss).
    - Si hay < 5 muestras de validación, omite early stopping y entrena
      durante todas las épocas (fallback gracioso para folds pequeños).

PÉRDIDA PARA CLASIFICACIÓN (corrección S4 de auditoría):
  Se usa BCEWithLogitsLoss en lugar de BCELoss + sigmoid explícito.
  BCEWithLogitsLoss aplica el log-sum-exp trick internamente, lo que evita
  NaN cuando sigmoid satura a exactamente 0.0 o 1.0 con logits grandes
  (frecuente en las primeras épocas sin datos normalizados).
  El forward() devuelve logits crudos (sin sigmoid) para clasificación.
  predict() aplica sigmoid post-hoc para obtener probabilidades [0, 1].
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
# Módulos PyTorch — importación diferida para no bloquear si no está instalado #
# ============================================================================ #

def _import_torch() -> Any:
    """
    Importa PyTorch de forma diferida.
    Lanza ImportError con mensaje claro si no está instalado.
    """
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
# Definición de la red LSTM (módulo PyTorch)                                   #
# ============================================================================ #

class _LSTMNet:
    """
    Red neuronal LSTM. Se construye dinámicamente para evitar imports
    en el nivel del módulo (permite importar lstm.py sin PyTorch instalado).

    Se instancia dentro de LSTMForecast._build_network().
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
            Número de features (columnas de X).
        hidden_size : int
            Número de neuronas en la capa LSTM.
        num_layers : int
            Capas LSTM apiladas. Dropout se aplica entre capas.
        dropout : float
            Tasa de dropout. 0.0 si num_layers=1 (PyTorch no aplica
            dropout con una sola capa).
        task_type : str
            "regression" o "classification".

        Returns
        -------
        nn.Module
            Red LSTM lista para entrenamiento.
        """
        torch = _import_torch()
        nn = _import_torch_nn()

        class LSTMNetwork(nn.Module):
            def __init__(self) -> None:
                super().__init__()
                # Dropout entre capas solo si num_layers > 1
                effective_dropout = dropout if num_layers > 1 else 0.0
                self.lstm = nn.LSTM(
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
                out, _ = self.lstm(x)
                # Tomar solo el último step temporal (many-to-one)
                out = out[:, -1, :]          # (batch_size, hidden_size)
                out = self.dropout(out)
                out = self.fc(out)           # (batch_size, 1)
                out = out.squeeze(-1)        # (batch_size,) — logits crudos
                # NO aplicar sigmoid aquí (S4): BCEWithLogitsLoss lo hace
                # internamente con el log-sum-exp trick. predict() aplica
                # sigmoid post-hoc para obtener probabilidades [0, 1].
                return out

        return LSTMNetwork()


# ============================================================================ #
# LSTMForecast                                                                  #
# ============================================================================ #


class LSTMForecast(BaseForecaster):
    """
    LSTM con PyTorch. Diseño secuencial sobre ventana de lookback días.

    Parámetros
    ----------
    task_type : str, default="regression"
        "regression"     → MSELoss + salida lineal.
        "classification" → BCEWithLogitsLoss; forward() devuelve logits,
                           predict() aplica sigmoid post-hoc → P(subida) ∈ [0,1].
    lookback : int, default=20
        Días de historia usados en cada predicción. El modelo requiere
        al menos ``lookback + 1`` muestras para entrenar.
    hidden_size : int, default=64
        Neuronas en la capa LSTM.
    num_layers : int, default=2
        Capas LSTM apiladas. Más capas = más capacidad pero más lento.
    dropout : float, default=0.2
        Regularización dropout. Se ignora si num_layers=1.
    epochs : int, default=50
        Épocas de entrenamiento. Usar 5-10 en tests.
    patience : int, default=10
        Épocas sin mejora de val_loss antes de early stopping.
        Alineado con GRUForecast (Frente C).
    batch_size : int, default=32
        Tamaño de batch en el DataLoader.
    lr : float, default=1e-3
        Learning rate del optimizador Adam.
    device : str, default="cpu"
        "cpu" | "cuda". Usar "cuda" si disponible en producción.
        Para el TFG: "cpu" es suficiente con datos de un solo ticker.
    """

    model_name: str = "lstm"
    task_type: str = "regression"
    requires_sequences: bool = True   # ← diferenciador clave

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

        self._network: Optional[Any] = None  # nn.Module
        self._feature_names: Optional[list] = None
        self._input_size: Optional[int] = None
        self._scaler: Optional[Any] = None   # StandardScaler (corrección C1)
        self._value_col_indices: Optional[np.ndarray] = None  # indices de non-_available
        self._is_fitted: bool = False
        self._actual_epochs: int = 0  # épocas realmente ejecutadas

    # ------------------------------------------------------------------ #
    # Interfaz BaseForecaster                                             #
    # ------------------------------------------------------------------ #

    def fit(self, X: pd.DataFrame, y: pd.Series) -> None:
        """
        Entrena la red LSTM sobre los datos de entrenamiento.

        Flujo interno:
          1. Validar parámetros (S3).
          2. Fitear StandardScaler sobre X_train value_cols (C1 + Frente C Fix 3).
             Las columnas _available se excluyen del scaler.
          3. Construir secuencias (lookback días) desde X normalizado.
          4. Split 85%/15% para early stopping (temporal — sin shuffle).
          5. Entrenar con Adam + MSELoss | BCEWithLogitsLoss (S4).
          6. Early stopping con patience épocas (Frente C Fix 2).
          7. Restaurar mejores pesos (menor val_loss).

        Parameters
        ----------
        X : pd.DataFrame
            Features con shift(1) aplicado. Shape: (n_samples, n_features).
            Mínimo necesario: n_samples > lookback + 1.
        y : pd.Series
            Para regresión: log-retornos continuos.
            Para clasificación: valores ya binarizados {0, 1} — la binarización
            (>0 → 1) la realiza _fit_model_for_task() en training.py antes de
            llamar a fit(). Este modelo no binariza internamente (M2).
        """
        from sklearn.preprocessing import StandardScaler  # noqa: PLC0415

        torch = _import_torch()
        nn = _import_torch_nn()

        # ── S3: Validación de parámetros ─────────────────────────────── #
        if self.lookback < 1:
            raise ValueError(
                f"LSTMForecast.fit(): lookback={self.lookback} debe ser >= 1."
            )
        if self.hidden_size < 1:
            raise ValueError(
                f"LSTMForecast.fit(): hidden_size={self.hidden_size} debe ser >= 1."
            )
        if self.num_layers < 1:
            raise ValueError(
                f"LSTMForecast.fit(): num_layers={self.num_layers} debe ser >= 1."
            )
        if not (0.0 <= self.dropout < 1.0):
            raise ValueError(
                f"LSTMForecast.fit(): dropout={self.dropout} debe estar en [0.0, 1.0)."
            )
        if self.epochs < 1:
            raise ValueError(
                f"LSTMForecast.fit(): epochs={self.epochs} debe ser >= 1."
            )
        if self.patience < 1:
            raise ValueError(
                f"LSTMForecast.fit(): patience={self.patience} debe ser >= 1."
            )
        if self.batch_size < 1:
            raise ValueError(
                f"LSTMForecast.fit(): batch_size={self.batch_size} debe ser >= 1."
            )
        if self.lr <= 0.0:
            raise ValueError(
                f"LSTMForecast.fit(): lr={self.lr} debe ser > 0."
            )

        n_samples, n_features = X.shape
        if n_samples <= self.lookback:
            raise ValueError(
                f"LSTMForecast.fit(): n_samples={n_samples} debe ser "
                f"> lookback={self.lookback}. "
                "Reduce lookback o aumenta el período de entrenamiento."
            )

        self._feature_names = list(X.columns)
        self._input_size = n_features
        device = torch.device(self.device)

        # ── C1 + Fix 3: StandardScaler excluye columnas _available ───── #
        # Las columnas _available son banderas binarias {0.0, 1.0} generadas
        # por _apply_fold_imputation. Escalarlas las convertiría en valores
        # fuera del rango {0,1}, destruyendo su semántica de disponibilidad.
        # El scaler solo fitea/transforma las value_cols (features continuas).
        feature_names = list(X.columns)
        self._value_col_indices = np.array(
            [i for i, c in enumerate(feature_names) if not c.endswith("_available")],
            dtype=np.intp,
        )

        X_arr = X.values.astype(np.float32)
        self._scaler = StandardScaler()

        if len(self._value_col_indices) < n_features:
            # Hay columnas _available: escalar solo value_cols
            X_scaled = X_arr.copy()
            X_scaled[:, self._value_col_indices] = self._scaler.fit_transform(
                X_arr[:, self._value_col_indices]
            )
        else:
            # Sin columnas _available: escalar todo (comportamiento original)
            X_scaled = self._scaler.fit_transform(X_arr)

        # ── M2: y ya llega binarizado para clasificación ──────────────── #
        y_arr = y.values.astype(np.float32)
        X_seq, y_seq = self._make_sequences(X_scaled, y_arr)
        n_seq = len(y_seq)

        # ── Construir red ─────────────────────────────────────────────── #
        self._network = _LSTMNet.build(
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
            # S4: BCEWithLogitsLoss evita NaN por saturación de sigmoid.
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
            shuffle=False,   # NO mezclar — preservar orden temporal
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
                # Gradient clipping — previene explosión de gradientes en LSTM
                torch.nn.utils.clip_grad_norm_(
                    self._network.parameters(), max_norm=1.0
                )
                optimizer.step()
                epoch_loss += loss.item()

            # ── Early stopping check ─────────────────────────────────── #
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
                            "LSTMForecast [%s]: early stopping en época %d/%d "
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
                    "LSTMForecast [%s] Época %d/%d — loss=%.6f",
                    self.task_type,
                    epoch,
                    self.epochs,
                    avg_loss,
                )

        # Restaurar mejores pesos si early stopping se activó
        if use_early_stopping and best_state_dict is not None:
            self._network.load_state_dict(best_state_dict)
            logger.info(
                "LSTMForecast: mejores pesos restaurados (val_loss=%.6f).",
                best_val_loss,
            )

        self._actual_epochs = stopped_epoch
        self._network.eval()
        self._is_fitted = True

        n_params = self.count_parameters()
        logger.info(
            "LSTMForecast entrenado: lookback=%d, hidden=%d, layers=%d, "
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
        Genera predicciones sobre nuevos datos.

        Para cada fila t de X, usa las últimas ``lookback`` filas como
        contexto. Se añaden ``lookback - 1`` filas de padding con ceros
        al inicio de forma sistemática (C2), lo que garantiza que todas
        las secuencias tienen shape (lookback, n_features) sin wrap-around.

        Normalización (C1 + Fix 3): se aplica self._scaler.transform() solo
        sobre las value_cols (no _available). Nunca se re-fitea el scaler.

        Para clasificación (S4): el forward() devuelve logits crudos;
        predict() aplica sigmoid post-hoc para obtener P(subida) en [0, 1].

        Returns
        -------
        np.ndarray
            Regresión     → log-retornos predichos (floats continuos).
            Clasificación → probabilidades P(subida) en [0, 1].
                            Para etiquetas 0/1: (predict() > 0.5).astype(int).
        """
        self._check_is_fitted()
        torch = _import_torch()

        device = torch.device(self.device)

        # ── C1 + Fix 3: Aplicar scaler solo a value_cols ─────────────── #
        X_arr = X.values.astype(np.float32)
        n_samples = len(X_arr)

        _vci = getattr(self, "_value_col_indices", None)
        if _vci is not None and len(_vci) < X_arr.shape[1]:
            # Hay columnas _available: transformar solo value_cols
            X_scaled = X_arr.copy()
            X_scaled[:, _vci] = self._scaler.transform(X_arr[:, _vci])
        else:
            # Sin columnas _available (incluyendo modelos backward-compat)
            X_scaled = self._scaler.transform(X_arr)

        # ── C2: Padding fijo de lookback-1 filas al inicio ────────────── #
        pad = np.zeros((self.lookback - 1, X_scaled.shape[1]), dtype=np.float32)
        X_padded = np.vstack([pad, X_scaled])

        preds = []
        self._network.eval()
        with torch.no_grad():
            for i in range(n_samples):
                seq = X_padded[i : i + self.lookback]  # (lookback, n_features)
                seq_tensor = torch.tensor(seq, dtype=torch.float32)
                seq_tensor = seq_tensor.unsqueeze(0).to(device)  # (1, lookback, n_features)
                logit = self._network(seq_tensor).item()
                # S4: sigmoid post-hoc para clasificación (forward devuelve logits)
                if self.task_type == "classification":
                    import math  # noqa: PLC0415
                    prob = 1.0 / (1.0 + math.exp(-logit))
                    preds.append(prob)
                else:
                    preds.append(logit)

        return np.array(preds, dtype=np.float64)

    def predict_proba(self, X: pd.DataFrame) -> Optional[np.ndarray]:
        """
        Solo para task_type="classification".
        Devuelve array (n, 2): [P(bajada), P(subida)].
        """
        if self.task_type != "classification":
            return None
        proba_up = self.predict(X)          # ya son probabilidades [0,1]
        proba_down = 1.0 - proba_up
        return np.column_stack([proba_down, proba_up])

    def get_params(self) -> Dict[str, Any]:
        return {
            "task_type": self.task_type,
            "lookback": self.lookback,
            "hidden_size": self.hidden_size,
            "num_layers": self.num_layers,
            "dropout": self.dropout,
            "epochs": self.epochs,
            "patience": self.patience,
            "batch_size": self.batch_size,
            "lr": self.lr,
            "device": self.device,
        }

    def set_params(self, **params: Any) -> None:
        """
        Actualiza hiperparámetros con validación de rangos (S3).

        Parámetros reconocidos y sus restricciones:
          lookback    >= 1
          hidden_size >= 1
          num_layers  >= 1
          dropout     en [0.0, 1.0)
          epochs      >= 1
          patience    >= 1
          batch_size  >= 1
          lr          > 0.0
          task_type   in {"regression", "classification"}
          device      str (no validado aquí — PyTorch lo validará en fit)

        Raises
        ------
        ValueError
            Si algún valor está fuera del rango válido.
        """
        valid = {
            "task_type", "lookback", "hidden_size", "num_layers",
            "dropout", "epochs", "patience", "batch_size", "lr", "device",
        }
        unknown = set(params) - valid
        if unknown:
            logger.warning(
                "LSTMForecast.set_params(): parámetros desconocidos ignorados: %s",
                unknown,
            )

        if "task_type" in params:
            v = str(params["task_type"])
            if v not in ("regression", "classification"):
                raise ValueError(
                    f"task_type='{v}' inválido. Opciones: 'regression', 'classification'."
                )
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

        # Invalidar red y scaler entrenados
        self._network = None
        self._scaler = None
        self._value_col_indices = None
        self._is_fitted = False

    def count_parameters(self) -> Optional[int]:
        """
        Cuenta los parámetros entrenables de la red LSTM.

        Returns
        -------
        int or None
            None si la red aún no ha sido construida (antes de fit()).
        """
        if self._network is None:
            return None
        return int(
            sum(p.numel() for p in self._network.parameters() if p.requires_grad)
        )

    def feature_importance(self) -> Optional[Dict[str, float]]:
        """LSTM no tiene feature importance nativa. Usar permutation_importance()."""
        return None

    def permutation_importance(
        self,
        X_val: pd.DataFrame,
        y_val: pd.Series,
        n_repeats: int = 5,
        random_state: int = 42,
    ) -> Dict[str, float]:
        """
        Permutation importance (Breiman 2001) para LSTM.

        Para cada feature mide cuánto empeora la métrica cuando se permuta
        aleatoriamente su columna en X_val. Mayor degradación = más importante.
        Valores normalizados a [0, 1] dividiéndolos por el máximo absoluto.

        Cita: Breiman, L. (2001). Random Forests. Machine Learning, 45(1), 5–32.
        Aunque introducido para Random Forest, el método es model-agnostic
        (Fisher, Rudin & Dominici 2019).

        Parameters
        ----------
        X_val : pd.DataFrame   Features de validación (mismas columnas que en fit).
        y_val : pd.Series      Target real para validación.
        n_repeats : int        Permutaciones por feature (default 5, igual que sklearn).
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
                "LSTMForecast.permutation_importance: X_val vacío o desalineado. "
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
                # Regression: higher MSE after permuting = feature important
                # Classification: lower accuracy after permuting = feature important
                drop = (perm_score - base_score
                        if self.task_type == "regression"
                        else base_score - perm_score)
                drops.append(drop)
            importances[col] = float(np.mean(drops))

        max_abs = max((abs(v) for v in importances.values()), default=1.0) or 1.0
        importances = {k: abs(v) / max_abs for k, v in importances.items()}

        logger.info(
            "LSTMForecast permutation_importance: %d features, top='%s' (%.4f)",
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
        """
        Transforma arrays planos en secuencias de longitud ``lookback``.

        Para cada índice t desde ``lookback`` hasta n_samples:
          X_seq[i] = X_arr[t-lookback : t]   shape: (lookback, n_features)
          y_seq[i] = y_arr[t]                 escalar

        El primer elemento predecible es el índice t=lookback,
        usando X[0:lookback] como contexto. Esto implica perder los
        primeros ``lookback`` días — documentar en la memoria como
        cost of context para LSTM.

        Parameters
        ----------
        X_arr : np.ndarray, shape (n_samples, n_features)
        y_arr : np.ndarray, shape (n_samples,)

        Returns
        -------
        X_seq : np.ndarray, shape (n_samples - lookback, lookback, n_features)
        y_seq : np.ndarray, shape (n_samples - lookback,)
        """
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
                "LSTMForecast: debes llamar a fit() antes de predict(). "
                "Si PyTorch no está disponible, instálalo con: pip install torch"
            )

    # ------------------------------------------------------------------ #
    # Serialización compatible con joblib                                 #
    # ------------------------------------------------------------------ #

    def __getstate__(self) -> Dict[str, Any]:
        """
        Prepara el estado para serialización con joblib/pickle.

        Solo guarda el state_dict de PyTorch (pesos), no el módulo
        completo. __setstate__ reconstruye la arquitectura y carga
        los pesos desde el state_dict. Esto elimina la redundancia
        señalada en M3 y reduce el tamaño del .pkl.

        Los tensores se mueven a CPU antes de serializar para garantizar
        compatibilidad en entornos sin GPU.
        """
        state = self.__dict__.copy()
        if self._network is not None:
            try:
                # M3: guardar SOLO el state_dict (no el módulo completo)
                state["_network_state_dict"] = self._network.cpu().state_dict()
                state["_network"] = None  # el módulo se reconstruye en __setstate__
            except Exception:
                state["_network"] = None
        return state

    def __setstate__(self, state: Dict[str, Any]) -> None:
        """Restaura el estado tras deserialización."""
        self.__dict__.update(state)
        # Si hay state_dict guardado, reconstruir la red y cargar los pesos
        if (
            "_network_state_dict" in state
            and state.get("_is_fitted", False)
            and state.get("_input_size") is not None
        ):
            try:
                network = _LSTMNet.build(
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
                    "LSTMForecast.__setstate__: no se pudo restaurar la red. "
                    "Necesitarás reentrenar. Error: %s",
                    exc,
                )
                self._is_fitted = False
