"""
api/main.py
============
Punto de entrada de la API REST de la Plataforma de Análisis S&P500.

EJECUTAR EN DESARROLLO:
  python -m api.main
  uvicorn api.main:app --reload --port 8000

SWAGGER UI:
  http://localhost:8000/docs

REDOC:
  http://localhost:8000/redoc

VARIABLES DE ENTORNO:
  DATABASE_URL   SQLAlchemy connection string. Default: postgresql://user:pass@localhost:5432/sp500
  MODEL_DIR      Directorio de modelos serializados. Default: models/
  LOG_LEVEL      Nivel de logging. Default: INFO
  ALLOWED_ORIGINS CORS origins separados por coma. Default: http://localhost:3000
"""

from __future__ import annotations

import logging
import os

import uvicorn
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse

from api.routers.analysis     import router as analysis_router
from api.routers.auth         import router as auth_router
from api.routers.backtest     import router as backtest_router
from api.routers.config       import router as config_router
from api.routers.data         import router as data_router
from api.routers.models       import router as models_router
from api.routers.optimization import router as optimization_router
from api.routers.predictions  import router as predictions_router

# ---------------------------------------------------------------------------
# Logging
# ---------------------------------------------------------------------------
logging.basicConfig(
    level=getattr(logging, os.getenv("LOG_LEVEL", "INFO")),
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)
logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Aplicación
# ---------------------------------------------------------------------------
app = FastAPI(
    title="S&P500 Analysis Platform API",
    description=(
        "Pipeline de datos financieros, predicciones ML y simulador de backtest. "
        "Desarrollado como TFG — Plataforma de Análisis Financiero S&P500.\n\n"
        "**Modelos disponibles:** baseline_mean, ridge, lasso, random_forest, xgboost, lstm\n\n"
        "**Flujo típico:**\n"
        "1. `GET /api/v1/models/list` — ver modelos disponibles.\n"
        "2. `POST /api/v1/models/retrain` — entrenar un modelo (devuelve job_id).\n"
        "3. `GET /api/v1/models/retrain/{job_id}` — esperar a que termine.\n"
        "4. `GET /api/v1/predictions/latest` — obtener la predicción más reciente.\n"
        "5. `POST /api/v1/backtest/run` — simular estrategia histórica.\n"
    ),
    version="1.0.0",
    docs_url="/docs",
    redoc_url="/redoc",
    openapi_tags=[
        {"name": "Predictions",  "description": "Predicciones de retorno más recientes e históricas."},
        {"name": "Models",       "description": "Gestión, comparativa y reentrenamiento de modelos."},
        {"name": "Optimization", "description": "Optimización de hiperparámetros con Optuna (Sharpe OOS)."},
        {"name": "Backtest",     "description": "Simulador de estrategias de trading."},
        {"name": "Data",         "description": "Acceso a precios, features y sentimiento."},
        {"name": "Analysis",     "description": "Análisis de resultados de backtest con IA (Groq LLM)."},
        {"name": "Config",       "description": "Presets de brokers y configuración del sistema."},
        {"name": "Auth",         "description": "Registro, login y sesión de usuario (JWT)."},
        {"name": "Health",       "description": "Estado de la API."},
    ],
)

# ---------------------------------------------------------------------------
# CORS — permite peticiones desde el frontend Next.js
# ---------------------------------------------------------------------------
# allow_origins: lista de orígenes explícitos (ej. https://stair-tfg.me en prod).
# Default vacío [] → solo el regex de localhost funciona, sin abrir a "*".
_allowed_origins_raw = os.getenv("ALLOWED_ORIGINS", "")
_allowed_origins = [o.strip() for o in _allowed_origins_raw.split(",") if o.strip()]

# El regex de localhost/127.0.0.1 (cualquier puerto) solo en desarrollo.
# Fail-closed: sin ENVIRONMENT puesta se asume producción y el regex se apaga
# (allow_origin_regex=None -> solo se honra ALLOWED_ORIGINS).
_environment = os.getenv("ENVIRONMENT", "production").strip().lower()
_is_dev = _environment in ("development", "dev", "local")
_localhost_regex = r"https?://(localhost|127\.0\.0\.1):\d+" if _is_dev else None

app.add_middleware(
    CORSMiddleware,
    allow_origins=_allowed_origins,
    allow_origin_regex=_localhost_regex,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# ---------------------------------------------------------------------------
# Routers
# ---------------------------------------------------------------------------
app.include_router(predictions_router,  prefix="/api/v1/predictions")
app.include_router(models_router,       prefix="/api/v1/models")
app.include_router(optimization_router, prefix="/api/v1/models")
app.include_router(backtest_router,     prefix="/api/v1/backtest")
app.include_router(data_router,         prefix="/api/v1/data")
app.include_router(analysis_router,     prefix="/api/v1/analysis")
app.include_router(config_router,       prefix="/api/v1/config")
app.include_router(auth_router,         prefix="/api/v1/auth")

# ---------------------------------------------------------------------------
# Endpoints de utilidad
# ---------------------------------------------------------------------------

@app.get("/", include_in_schema=False)
def root():
    """Redirige a /docs para que la URL raíz no devuelva 404."""
    return JSONResponse({"message": "S&P500 API v1.0.0 — visita /docs"})


@app.get(
    "/health",
    tags=["Health"],
    summary="Health check",
    description="Devuelve el estado de la API. Usar para monitorización y CI.",
)
def health_check():
    """
    Health check básico. No comprueba la DB para no bloquear
    en entornos sin conexión (e.g. tests de CI).
    """
    from data_pipeline.ml.models.registry import list_models  # noqa: PLC0415
    try:
        n_models = len(list_models())
        registry_ok = True
    except Exception:
        n_models = 0
        registry_ok = False

    return {
        "status":      "ok" if registry_ok else "degraded",
        "version":     "1.0.0",
        "n_models":    n_models,
        "registry_ok": registry_ok,
    }


# ---------------------------------------------------------------------------
# Manejadores de error globales
# ---------------------------------------------------------------------------

@app.exception_handler(ValueError)
async def value_error_handler(request, exc):
    """Convierte ValueError no capturado en 422 con formato estándar.

    Red de seguridad para excepciones no capturadas por ningún router: su
    contenido es impredecible, así que nunca se refleja al cliente.
    """
    logger.error("ValueError no capturado en %s: %s", request.url.path, exc, exc_info=True)
    return JSONResponse(
        status_code=422,
        content={"error": "ValueError", "message": "Parámetros de la petición inválidos.", "detail": None},
    )


@app.exception_handler(FileNotFoundError)
async def not_found_handler(request, exc):
    """Convierte FileNotFoundError no capturado en 404.

    str(exc) de un FileNotFoundError incluye la ruta completa del fichero
    (estructura de directorios del contenedor), así que nunca se refleja
    al cliente.
    """
    logger.error("FileNotFoundError no capturado en %s: %s", request.url.path, exc, exc_info=True)
    return JSONResponse(
        status_code=404,
        content={"error": "NotFound", "message": "Recurso no encontrado.", "detail": None},
    )


# ---------------------------------------------------------------------------
# Entrypoint
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    uvicorn.run(
        "api.main:app",
        host="0.0.0.0",
        port=8000,
        reload=True,
        log_level=os.getenv("LOG_LEVEL", "info").lower(),
    )
# ghcr layer test
