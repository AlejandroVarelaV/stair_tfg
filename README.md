# STAIR — S&P500 Analyst

STAIR es una plataforma de investigación académica que combina un pipeline de datos financieros, modelos de Machine Learning para predicción de retornos direccionales del S&P 500 (vía el ETF SPY) y un simulador de backtest, expuestos a través de una API REST y un frontend web.

**Sitio desplegado:** [https://stair-tfg.me](https://stair-tfg.me)

> STAIR es una plataforma de investigación desarrollada en el ámbito académico. La información, predicciones y simulaciones que ofrece NO constituyen asesoramiento financiero, recomendación de inversión ni invitación a operar en los mercados. Las rentabilidades pasadas no garantizan resultados futuros. Cualquier decisión de inversión es responsabilidad exclusiva del usuario.

---

## ⚠️ Aviso importante

Este repositorio contiene el código de producción de STAIR con fines de **transparencia**, no de reproducibilidad directa. El objetivo es que se pueda inspeccionar cómo está construido el sistema. **No es un paquete plug-and-play**: para reproducir el experimento harían falta claves de API propias (AlphaVantage, FRED, Finnhub, Groq), el diccionario Loughran-McDonald (no redistribuido; ver [`data_pipeline/data/lm_dictionary/README.md`](data_pipeline/data/lm_dictionary/README.md)) y poblar la base de datos vía el pipeline de ingesta. El código se publica tal cual corre en producción.

---

## Arquitectura

```
   Frontend (Next.js, Vercel)
            │  HTTPS
            ▼
   Caddy (reverse proxy, TLS, api.stair-tfg.me)
            │  red interna Docker
            ▼
   API FastAPI (Docker, droplet)
            │
            ▼
   PostgreSQL 16 (Docker, red interna, sin puerto expuesto)

   Prefect (orquestación del pipeline de datos, proceso aparte)
```

- **Backend:** FastAPI (`api/`), servido con `uvicorn`.
- **Base de datos:** PostgreSQL 16, accedida vía SQLAlchemy/`asyncpg`/`psycopg2`. Migraciones versionadas en [`database/migrations/`](database/migrations/) (31 ficheros, `000_base.sql` → `030_sp500_constituents.sql`), aplicadas con [`database/migrate.py`](database/migrate.py).
- **Pipeline de datos:** orquestado con [Prefect](https://www.prefect.io/) (`data_pipeline/flows/daily_pipeline.py`).
- **Modelos ML:** scikit-learn, XGBoost, PyTorch (LSTM/GRU), Optuna para HPO, SHAP para interpretabilidad — ver [`requirements.txt`](requirements.txt).
- **Frontend:** Next.js 14 (`frontend/sp500-ui/sp500-ui/`), React 18, TypeScript, TanStack Query, Zustand, Tailwind CSS, Recharts, `next-intl` (es/en/gl).
- **Despliegue:** Docker Compose (`postgres` → `migrate` → `backend` → `caddy`) en un droplet; frontend en Vercel. Reverse proxy Caddy con TLS y cabeceras de seguridad (HSTS, `X-Frame-Options`, `nosniff`).
- **CORS:** configurado en `api/main.py` vía la variable `ALLOWED_ORIGINS` (lista explícita de orígenes, sin wildcard `*`); el regex de `localhost`/`127.0.0.1` solo se activa para desarrollo.

## Pipeline de datos

El flow principal (`data_pipeline/flows/daily_pipeline.py`, Prefect) documenta explícitamente su secuencia:

0. Cargar configuración (`settings.yaml` + variables de entorno).
1. Obtener tickers activos de la base de datos.
2. Obtener la última fecha de datos por ticker.
3. Fetch de precios (AlphaVantage / yfinance).
4. Fetch de datos macroeconómicos (FRED).
4.5. Fetch de sentimiento (VIX + noticias AlphaVantage/Finnhub).
5. Validar datos crudos.
6. Calcular spreads de tipos de interés.
7. Generar features técnicas (volatilidad, momentum, retornos).
7.6. Fusionar el sentimiento en los datos con features.
8. Validación cruzada de fuentes (`data_pipeline/tasks/cross_validation.py`).
9. Persistir en `market_features` (UPSERT).
10. Registrar la ejecución en `pipeline_runs`.
11. Pre-generar briefings con LLM (best-effort, varios locales/tickers).

Tareas individuales en [`data_pipeline/tasks/`](data_pipeline/tasks/): ingesta (`ingestion.py`), limpieza (`cleaning.py`), features (`features.py`), sentimiento AlphaVantage (`sentiment.py`), sentimiento Finnhub (`finnhub_news.py`), sentimiento GDELT (`gdelt_news.py`), léxico Loughran-McDonald (`lm_sentiment.py`), features macro (`macro_features.py`), validación (`validation.py`), almacenamiento (`storage.py`), briefings (`briefing.py`), componentes del índice (`constituents.py`).

## Feature engineering

El contrato de features está centralizado en [`data_pipeline/ml/ml_contract.py`](data_pipeline/ml/ml_contract.py). El núcleo común (`CORE_FEATURE_COLS`) tiene **44 features**, organizadas en 8 categorías:

| Categoría | nº | Features |
|---|---|---|
| Volatilidad | 6 | `vol_5d`, `vol_10d`, `vol_21d`, `vol_63d`, `vol_126d`, `vol_252d` |
| Momentum corto/medio | 8 | `momentum_5d`, `momentum_10d`, `momentum_21d`, `momentum_63d`, `momentum_126d`, `mom_1m`, `mom_3m`, `mom_6m` |
| Momentum largo | 3 | `momentum_252d`, `mom_12m`, `mom_accel` |
| Tendencia / régimen | 5 | `macd_histogram`, `is_bull_regime`, `dist_sma50`, `dist_sma200`, `rsi_14` |
| Volatilidad relativa | 6 | `dist_to_rolling_high`, `rolling_drawdown_3m`, `bb_position`, `vol_zscore`, `vol_ratio_6m`, `vol_change_21d` |
| VIX | 5 | `vix_level`, `vix_above_20`, `vix_above_30`, `vix_ratio_6m`, `vix_change_21d` |
| Macro | 6 | `yield_spread_10y3m`, `fed_funds_rate`, `fed_funds_change_21d`, `fed_raising_cycle`, `epu_normalized`, `fear_greed_proxy` |
| Estacional | 5 | `is_january`, `is_december`, `is_may_to_october`, `month_of_year`, `prev_day_was_down` |

Además, hay 3 "extras" opcionales con cobertura histórica parcial: `tlt_return_21d` (ETF TLT), `gld_close_norm` (ETF GLD) y `news_sentiment_score` (sentimiento de noticias). Los modelos con soporte nativo de NaN (XGBoost, Random Forest, stacking) suman también `news_lm_pos_ratio`, `news_lm_neg_ratio` y `news_lm_polarity` (léxico Loughran-McDonald). El mapeo exacto de qué features usa cada modelo está en `FEATURE_COLS_BY_MODEL` (mismo fichero).

El target se calcula a `horizon` períodos vista sobre el retorno logarítmico, en tres granularidades soportadas: `daily`, `weekly`, `monthly` (`SUPPORTED_GRANULARITIES` en `ml_contract.py`).

## Modelos

Registrados en [`data_pipeline/ml/models/registry.py`](data_pipeline/ml/models/registry.py):

| Nombre | Tipo de tarea | Familia |
|---|---|---|
| `baseline_mean` | Regresión | Baseline (media histórica de retorno) |
| `ridge` | Regresión | Lineal regularizado (L2) |
| `lasso` | Regresión | Lineal regularizado (L1) |
| `random_forest` | Regresión | Ensemble de árboles |
| `xgboost` | Regresión | Gradient boosting |
| `lstm` | Regresión | Red neuronal recurrente (PyTorch) |
| `gru` | Regresión | Red neuronal recurrente (PyTorch) |
| `random_forest_clf` | Clasificación | Ensemble de árboles (dirección) |
| `xgboost_clf` | Clasificación | Gradient boosting (dirección) |
| `stacking_clf` | Clasificación | Stacking (meta-modelo logístico sobre RF+XGBoost) |

Cada modelo hereda de `BaseForecaster` (`data_pipeline/ml/models/base.py`), que expone `task_type` (`"regression"` o `"classification"`). El enfoque combina modelos de regresión (predicen el retorno) y modelos de clasificación dedicados (predicen la dirección: subida/bajada), evaluados sobre combinaciones de ticker, horizonte y granularidad. Hiperparámetros optimizables vía Optuna (`data_pipeline/ml/hpo.py`, `optuna_objectives.py`, `optuna_studies.py`).

## Evaluación y hallazgo honesto

El sistema se evalúa out-of-sample con validación temporal sobre 80 combinaciones
modelo–horizonte–granularidad. **Hallazgo principal:** ningún modelo supera de forma
estadísticamente robusta a la baseline estadística de referencia (baseline_mean, que
predice el retorno medio histórico). Dos combinaciones (una semanal y una mensual)
quedan numéricamente por encima de esa baseline, la mejor —LSTM semanal (horizonte
1)— por un +13 % relativo en Sharpe ratio out-of-sample (0.83 frente a 0.74). Sin
embargo, habiendo
evaluado 80 combinaciones, cierto grado de sobre-rendimiento aparente es esperable por
puro azar: es el problema de las comparaciones múltiples (seleccionar el máximo de 80
estimaciones ruidosas sesga el resultado al alza aunque ninguna estrategia tenga
habilidad real). Bajo esa óptica, la ventaja observada es consistente con lo que
produciría el ruido de muestreo, y no se interpreta como evidencia de capacidad
predictiva. Si dicha ventaja persiste es una cuestión abierta que el despliegue en
producción evalúa de forma prospectiva mediante *forward testing* (ver
`GET /api/v1/predictions/forward`), acumulando observaciones out-of-sample genuinas
posteriores al periodo de entrenamiento.

> Las cifras corresponden a un snapshot congelado de la base de datos con fecha de
> corte 2026-06-17. La evaluación completa, con metodología y tablas por
> combinación, se documenta en la memoria del TFG (UDC, 2026).

## API REST

Base URL en producción: `https://api.stair-tfg.me`. Documentación interactiva en `/docs` (Swagger UI) y `/redoc`.

| Método | Ruta | Router |
|---|---|---|
| `GET` | `/health` | Health check |
| `GET` | `/api/v1/predictions/latest` | `predictions` |
| `GET` | `/api/v1/predictions/history` | `predictions` |
| `GET` | `/api/v1/predictions/forward` | `predictions` |
| `GET` | `/api/v1/predictions/{ticker}` | `predictions` |
| `GET` | `/api/v1/models/list` | `models` |
| `GET` | `/api/v1/models/performance` | `models` |
| `POST` | `/api/v1/models/retrain` | `models` |
| `GET` | `/api/v1/models/{model_name}/feature-importance` | `models` |
| `GET` | `/api/v1/models/performance/by-period` | `models` |
| `GET` | `/api/v1/models/retrain/{job_id}` | `models` |
| `POST` | `/api/v1/models/optimize` | `optimization` |
| `GET` | `/api/v1/models/optimize/{job_id}/status` | `optimization` |
| `DELETE` | `/api/v1/models/optimize/study` | `optimization` |
| `DELETE` | `/api/v1/models/optimize/{job_id}` | `optimization` |
| `GET` | `/api/v1/models/optimize/history` | `optimization` |
| `GET` | `/api/v1/models/optimize/study/trials` | `optimization` |
| `GET` | `/api/v1/models/optimize/study/best_params` | `optimization` |
| `POST` | `/api/v1/backtest/run` | `backtest` |
| `GET` | `/api/v1/data/prices` | `data` |
| `GET` | `/api/v1/data/features` | `data` |
| `GET` | `/api/v1/data/sentiment` | `data` |
| `GET` | `/api/v1/data/constituents` | `data` |
| `GET` | `/api/v1/data/stats` | `data` |
| `GET` | `/api/v1/data/news` | `data` |
| `GET` | `/api/v1/data/briefing` | `data` |
| `POST` | `/api/v1/analysis/backtest-summary` | `analysis` |
| `GET` | `/api/v1/config/broker_presets` | `config` |

## Despliegue

Topología definida en [`docker-compose.yml`](docker-compose.yml): `postgres` (sin puerto expuesto, solo red interna) → `migrate` (one-shot, aplica migraciones) → `backend` (FastAPI, sin puerto expuesto) → `caddy` (único servicio con puertos 80/443 públicos, reverse proxy con TLS hacia `api.stair-tfg.me`, ver [`Caddyfile`](Caddyfile)).

Los secretos (contraseña de Postgres, `GROQ_API_KEY`, etc.) se inyectan vía un fichero `.env` en la raíz del droplet — **no versionado**. La plantilla con los campos requeridos está en [`deploy/.env.prod.example`](deploy/.env.prod.example). El resto de configuración de build/imagen del backend está en [`deploy/Dockerfile.backend`](deploy/Dockerfile.backend).

## Ejecución local (best-effort)

No es un proceso turnkey: requiere claves de API propias y una base de datos poblada.

1. Backend: `pip install -r requirements.txt` (y opcionalmente [`requirements-dev.txt`](requirements-dev.txt) para tests/Playwright).
2. Copiar [`env.example`](env.example) a `.env` y rellenar `DATABASE_URL`, `FRED_API_KEY`, `ALPHAVANTAGE_API_KEY` (ver comentarios del propio fichero para dónde obtener cada clave).
3. Crear la base de datos y aplicar migraciones: `python database/migrate.py`.
4. Poblar datos ejecutando el pipeline (`data_pipeline/flows/daily_pipeline.py`) o los scripts de backfill en [`scripts/`](scripts/) — requiere las claves de API y, para el sentimiento LM, el diccionario Loughran-McDonald (ver aviso arriba).
5. Levantar la API: `uvicorn api.main:app --reload --port 8000` (Swagger en `http://localhost:8000/docs`).
6. Frontend: dentro de `frontend/sp500-ui/sp500-ui/`, `npm install && npm run dev`, con `NEXT_PUBLIC_API_URL=http://localhost:8000` (ver [`frontend/sp500-ui/sp500-ui/.env.example`](frontend/sp500-ui/sp500-ui/.env.example)).
7. Tests: `pytest` (configuración en [`pytest.ini`](pytest.ini), suite en `data_pipeline/tests/`).

Alternativamente, `docker-compose.yml` levanta backend + Postgres + Caddy en local si se dispone de un `.env` propio.

## Web audit agent

[`agent/`](agent/) contiene un agente en Python que audita stair-tfg.me con la API de Anthropic (SEO, accesibilidad, cabeceras de seguridad, rutas internas y páginas legales) y devuelve un backlog priorizado en el que cada hallazgo cita evidencias medidas. Solo diagnostica: las correcciones se revisan aparte. Está diseñado para ejecutarse semanalmente mediante cron; actualmente está en pausa. Documentación (en inglés), diagramas y un ejemplo de salida en [`agent/README.md`](agent/README.md). El historial de cambios está en [`CHANGELOG.md`](CHANGELOG.md).

## Estructura del proyecto

```
stair_tfg/
├── agent/                  # Agente de auditoría web (ver agent/README.md)
├── api/                    # Backend FastAPI (routers, schemas, workers)
├── data_pipeline/          # Pipeline de datos, features y modelos ML
│   ├── backtest/           # Motor de backtest (métricas, tax, sizing)
│   ├── config/             # settings.yaml
│   ├── data/                # Diccionario LM (solo README, CSV no redistribuido)
│   ├── flows/               # Flow principal Prefect (daily_pipeline.py)
│   ├── migrations/          # Scripts de migración puntual de datos
│   ├── ml/                  # Contrato de features, modelos, HPO
│   ├── tasks/                # Tareas del pipeline (ingesta, features, sentimiento...)
│   └── tests/                 # Suite de tests (pytest)
├── database/                  # Migraciones SQL y utilidades de esquema
├── deploy/                    # Dockerfile, requirements de despliegue, plantilla .env
├── frontend/sp500-ui/          # Frontend Next.js 14
├── scripts/                    # Scripts de backfill, mantenimiento y diagnóstico
├── docker-compose.yml            # Orquestación: postgres → migrate → backend → caddy
├── Caddyfile                     # Reverse proxy / TLS
└── env.example                    # Plantilla de variables de entorno
```

## Licencia

Código publicado bajo licencia MIT — ver [`LICENSE`](LICENSE). La licencia cubre el código fuente; **no** cubre los datos generados por el pipeline ni el diccionario Loughran-McDonald, que tiene su propia licencia de uso académico (ver [`data_pipeline/data/lm_dictionary/README.md`](data_pipeline/data/lm_dictionary/README.md)).

## Cita académica

Trabajo de Fin de Grao, Universidade da Coruña (UDC), 2026.
