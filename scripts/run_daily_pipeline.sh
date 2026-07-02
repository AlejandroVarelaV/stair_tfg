#!/usr/bin/env bash
# run_daily_pipeline.sh
# Wrapper para la ejecución diaria del pipeline de datos financieros.
# Carga .env, activa el venv y escribe log con timestamp.
# Ver scripts/install_cron.md para instrucciones de automatización.
set -euo pipefail

REPO_DIR="$(cd "$(dirname "$0")/.." && pwd)"
cd "$REPO_DIR"
export PYTHONPATH="$REPO_DIR"
LOG_DIR="${REPO_DIR}/logs"
LOG_FILE="${LOG_DIR}/daily_pipeline_$(date +%Y%m%d).log"

mkdir -p "${LOG_DIR}"

# Cargar variables de entorno desde .env (ignorar comentarios y líneas vacías)
if [[ -f "${REPO_DIR}/.env" ]]; then
    set -a
    # shellcheck disable=SC1090
    source <(grep -v '^#' "${REPO_DIR}/.env" | grep -v '^[[:space:]]*$')
    set +a
fi

# Activar entorno virtual
if [[ -f "${REPO_DIR}/venv/bin/activate" ]]; then
    # shellcheck disable=SC1091
    source "${REPO_DIR}/venv/bin/activate"
fi

export PREFECT_API_URL="${PREFECT_API_URL:-http://127.0.0.1:4200/api}"

echo "=== Pipeline diario — $(date '+%Y-%m-%d %H:%M:%S') ===" | tee -a "${LOG_FILE}"

python -m data_pipeline.flows.daily_pipeline \
    --db-url "${DATABASE_URL:-postgresql:///market_data}" \
    2>&1 | tee -a "${LOG_FILE}"

echo "=== Pipeline completado — $(date '+%Y-%m-%d %H:%M:%S') ===" | tee -a "${LOG_FILE}"
