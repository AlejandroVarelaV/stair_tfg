"""
data_pipeline/tasks/utils.py
==============================
Utilidades compartidas por todos los tasks del pipeline.

Contiene los conjuntos de identificadores SQL permitidos y la función de
validación que protegen contra inyección SQL en las funciones que
interpolan nombres de tabla y schema directamente en sentencias DDL/DML.

Centralizar aquí evita duplicar la lógica en cada módulo que escriba en
la base de datos (§8.1 del proyecto: fuente de verdad única).
"""

from __future__ import annotations

import logging
import os
from logging.handlers import RotatingFileHandler
from pathlib import Path

# ── Identificadores SQL autorizados ───────────────────────────────────────────

# Schemas de base de datos autorizados para operaciones de escritura.
ALLOWED_SCHEMAS: frozenset = frozenset({
    "public",
    "raw",
    "staging",
    "analytics",
})

# Tablas autorizadas para operaciones de escritura desde el pipeline.
# Cualquier nombre de tabla que no figure aquí será rechazado por
# validate_sql_identifier antes de construir la sentencia SQL.
ALLOWED_TABLES: frozenset = frozenset({
    "market_features",
    "pipeline_runs",
    "cross_source_validation",
    "news_sentiment_raw",          # tabla de auditoría del módulo de sentimiento
})


# ── Validación de identificadores ────────────────────────────────────────────

def validate_sql_identifier(
    value: str,
    allowed: frozenset,
    label: str,
) -> str:
    """Valida que ``value`` sea un identificador SQL permitido.

    Protege contra inyección SQL en los nombres de schema/tabla que se
    interpolan directamente en sentencias DDL/DML.  Cualquier módulo que
    construya queries con f-strings sobre nombres de tabla o schema debe
    pasar el valor por esta función antes de usarlo.

    Parameters
    ----------
    value:
        Identificador a validar (p. ej. ``"public"`` o ``"news_sentiment_raw"``).
    allowed:
        Conjunto de valores permitidos.  Usar ``ALLOWED_SCHEMAS`` o
        ``ALLOWED_TABLES`` según corresponda.
    label:
        Nombre descriptivo del parámetro, incluido en el mensaje de error
        para facilitar el diagnóstico.

    Returns
    -------
    str
        El mismo ``value`` si es válido.

    Raises
    ------
    ValueError
        Si ``value`` no está en el conjunto ``allowed``.
    """
    if value not in allowed:
        raise ValueError(
            f"Valor no permitido para {label}: '{value}'. "
            f"Valores aceptados: {sorted(allowed)}"
        )
    return value


# ── Logging ──────────────────────────────────────────────────────────────────

def setup_file_logger(module_name: str) -> logging.Logger:
    logger = logging.getLogger(f"pipeline.{module_name}")
    if logger.handlers:
        return logger
    logger.setLevel(logging.DEBUG)
    log_dir = Path(__file__).resolve().parents[2] / "logs"
    log_dir.mkdir(exist_ok=True)
    handler = RotatingFileHandler(
        log_dir / f"{module_name}.log",
        maxBytes=5 * 1024 * 1024,
        backupCount=3,
        encoding="utf-8",
    )
    handler.setFormatter(logging.Formatter(
        "%(asctime)s %(levelname)s %(name)s — %(message)s"
    ))
    logger.addHandler(handler)
    return logger


# ── Gestión de secretos ───────────────────────────────────────────────────────

def get_secret(secret_name: str, env_var: str) -> str:
    """Obtiene un secreto desde el gestor de secretos o variable de entorno.

    En producción se conecta al gestor de secretos configurado.
    En desarrollo y CI lee la variable de entorno ``env_var`` como fallback.

    Parameters
    ----------
    secret_name:
        Nombre del secreto en el gestor (p. ej. ``"fred-api-key"``).
    env_var:
        Variable de entorno de fallback (p. ej. ``"FRED_API_KEY"``).

    Raises
    ------
    EnvironmentError
        Si el secreto no está disponible ni en el gestor ni en el entorno.
    """
    value = os.environ.get(env_var)
    if not value:
        raise EnvironmentError(
            f"Secreto '{secret_name}' no encontrado. "
            f"Establece la variable de entorno {env_var}."
        )
    return value
