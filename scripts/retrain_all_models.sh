#!/usr/bin/env bash
# scripts/retrain_all_models.sh
# Reentrena 10 modelos × 3 horizontes × 3 granularidades = 90 jobs vía REST.
# Hace polling cada 5s hasta que todos terminan.
# Imprime tabla resumen agrupada por granularidad al final.
#
# Nota: Lasso se lanza con alpha=0.0001 (override puntual para separarlo de
# baseline_mean). El default del registry sigue siendo 0.001.
#
# Nota: el backend ya guarda métricas completas para clasificadores
# (roc_auc, f1, brier_score, mcc, precision, recall). directional_accuracy
# es la única métrica de clasificación que se muestra en este resumen porque
# es comparable con los modelos de regresión.

set -uo pipefail

API="${API_BASE:-http://localhost:8000}"
TICKER="SPY"
GRANULARITIES=("daily" "weekly" "monthly")
HORIZONS=(1 5 21)

MODELS=(
  baseline_mean
  ridge
  lasso
  random_forest
  xgboost
  lstm
  gru
  random_forest_clf
  xgboost_clf
  stacking_clf
)

task_type_for() {
  case "$1" in
    *_clf) echo "classification" ;;
    *)     echo "regression" ;;
  esac
}

# ─── Verificaciones previas ──────────────────────────────────────────────────

command -v jq >/dev/null 2>&1 || { echo "ERROR: instala jq con 'sudo apt install jq'"; exit 1; }

if ! curl -sf "$API/health" >/dev/null 2>&1; then
  echo "ERROR: backend no responde en $API/health"
  echo ""
  echo "Arranca uvicorn primero:"
  echo "  cd ~/TFG/version_final && source venv/bin/activate && export \$(grep -v '^#' .env | xargs)"
  echo "  uvicorn api.main:app --reload --port 8000"
  exit 1
fi

total_jobs=$(( ${#MODELS[@]} * ${#HORIZONS[@]} * ${#GRANULARITIES[@]} ))

echo "==========================================================="
echo "Reentrenamiento masivo: ${#MODELS[@]} modelos × ${#HORIZONS[@]} horizontes × ${#GRANULARITIES[@]} granularidades = $total_jobs jobs"
echo "API: $API | Ticker: $TICKER"
echo "Granularidades: ${GRANULARITIES[*]}"
echo "Inicio: $(date '+%Y-%m-%dT%H:%M:%S')"
echo "==========================================================="

# ─── Lanzar todos los jobs ───────────────────────────────────────────────────
JOB_IDS=()
JOB_LABELS=()

for granularity in "${GRANULARITIES[@]}"; do
  echo ""
  echo "── Lanzando granularity=$granularity ──"

  for model in "${MODELS[@]}"; do
    for h in "${HORIZONS[@]}"; do
      task=$(task_type_for "$model")
      label="${model}@h=${h}@${granularity}"

      if [[ "$model" == "lasso" ]]; then
        body="{
          \"ticker\": \"$TICKER\",
          \"model_name\": \"$model\",
          \"granularity\": \"$granularity\",
          \"horizon\": $h,
          \"task_type\": \"$task\",
          \"params\": { \"alpha\": 0.0001 }
        }"
      else
        body="{
          \"ticker\": \"$TICKER\",
          \"model_name\": \"$model\",
          \"granularity\": \"$granularity\",
          \"horizon\": $h,
          \"task_type\": \"$task\"
        }"
      fi

      response=$(curl -s -X POST "$API/api/v1/models/retrain" \
        -H "Content-Type: application/json" \
        -d "$body" 2>/dev/null) || response=""

      job_id=$(echo "$response" | jq -r '.job_id // empty' 2>/dev/null) || job_id=""

      if [[ -z "$job_id" ]]; then
        echo "  ✗ FALLO al lanzar $label: ${response:-sin respuesta del servidor}"
      else
        JOB_IDS+=("$job_id")
        JOB_LABELS+=("$label")
        echo "  ✓ Lanzado $label → $job_id"
      fi
    done
  done
done

echo ""
echo "Total jobs en cola: ${#JOB_IDS[@]} / $total_jobs"
echo "Esperando completion (polling cada 5s)..."
echo ""

# ─── Polling: esperar a que todos terminen ───────────────────────────────────
declare -A FINAL_STATUS=()
declare -A FINAL_DIRACC=()
declare -A FINAL_ERROR=()

while true; do
  pending=0

  for i in "${!JOB_IDS[@]}"; do
    job="${JOB_IDS[$i]}"
    label="${JOB_LABELS[$i]}"

    [[ -n "${FINAL_STATUS[$job]:-}" ]] && continue

    status_resp=$(curl -s "$API/api/v1/models/retrain/$job" 2>/dev/null) || status_resp=""
    status=$(echo "$status_resp" | jq -r '.status // "unknown"' 2>/dev/null) || status="unknown"

    case "$status" in
      done)
        diracc=$(echo "$status_resp" | jq -r '.result.directional_acc // "—"' 2>/dev/null) || diracc="—"
        FINAL_STATUS[$job]="done"
        FINAL_DIRACC[$job]="$diracc"
        echo "  ✓ $label completado (dir_acc=$diracc)"
        ;;
      error)
        err=$(echo "$status_resp" | jq -r '.error // "unknown error"' 2>/dev/null) || err="unknown error"
        FINAL_STATUS[$job]="error"
        FINAL_ERROR[$job]="$err"
        echo "  ✗ $label FALLÓ: $err"
        ;;
      queued|running)
        pending=$((pending + 1))
        ;;
      *)
        pending=$((pending + 1))
        ;;
    esac
  done

  [[ $pending -eq 0 ]] && break

  echo "  ... $pending jobs pendientes — $(date '+%H:%M:%S')"
  sleep 5
done

# ─── Resumen tabular agrupado por granularidad ───────────────────────────────
echo ""
echo "==========================================================="
echo "RESUMEN — Reentrenamiento completado: $(date '+%Y-%m-%dT%H:%M:%S')"
echo "==========================================================="

n_done=0
n_error=0

for granularity in "${GRANULARITIES[@]}"; do
  echo ""
  echo "──── Granularity: $granularity ────"
  printf "%-32s %-10s %-15s\n" "Job" "Status" "Dir.Acc"
  printf "%-32s %-10s %-15s\n" "--------------------------------" "----------" "---------------"

  for i in "${!JOB_IDS[@]}"; do
    job="${JOB_IDS[$i]}"
    label="${JOB_LABELS[$i]}"

    [[ "$label" == *"@${granularity}" ]] || continue

    status="${FINAL_STATUS[$job]:-unknown}"

    if [[ "$status" == "done" ]]; then
      n_done=$((n_done + 1))
      diracc="${FINAL_DIRACC[$job]:-—}"
      if [[ "$diracc" != "—" && "$diracc" != "null" && "$diracc" != "" ]]; then
        pct=$(awk -v v="$diracc" 'BEGIN { printf "%.2f%%", v * 100 }')
        printf "%-32s %-10s %-15s\n" "$label" "✓ done" "$pct"
      else
        printf "%-32s %-10s %-15s\n" "$label" "✓ done" "—"
      fi
    elif [[ "$status" == "error" ]]; then
      n_error=$((n_error + 1))
      err="${FINAL_ERROR[$job]:-unknown}"
      err_short="${err:0:40}"
      printf "%-32s %-10s %-15s\n" "$label" "✗ error" "$err_short"
    else
      printf "%-32s %-10s %-15s\n" "$label" "? unknown" "—"
    fi
  done
done

echo ""
echo "==========================================================="
echo "Total: $n_done done, $n_error errors, ${#JOB_IDS[@]} lanzados de $total_jobs esperados"
echo "==========================================================="
