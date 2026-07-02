#!/bin/bash
# Reentrenar lstm y gru en daily para los 3 horizontes.
# Genera permutation importance en model_shap_importance (method='permutation_importance').
# Prerequisito: migración 016 aplicada.
# Coste estimado: ~10-15 minutos total (CPU).

set -euo pipefail

API_URL="${API_URL:-http://localhost:8000}"

for h in 1 5 21; do
  for m in lstm gru; do
    echo "═══════════════════════════════════════════════════"
    echo "Reentrenando $m | horizon=$h | granularity=daily"
    echo "═══════════════════════════════════════════════════"

    JOB_RESPONSE=$(curl -s -X POST "$API_URL/api/v1/models/retrain" \
      -H "Content-Type: application/json" \
      -d "{\"ticker\":\"SPY\",\"granularity\":\"daily\",\"horizon\":$h,\"model_name\":\"$m\"}")

    echo "Respuesta: $JOB_RESPONSE"
    JOB_ID=$(echo "$JOB_RESPONSE" | python3 -c "import sys, json; print(json.load(sys.stdin).get('job_id', ''))" 2>/dev/null || echo "")

    if [ -z "$JOB_ID" ]; then
      echo "  ERROR: no se pudo obtener job_id. Respuesta del servidor arriba."
      continue
    fi
    echo "  Job lanzado: $JOB_ID"

    # Polling cada 5s hasta que termine
    while true; do
      STATUS=$(curl -s "$API_URL/api/v1/models/retrain/$JOB_ID" | \
        python3 -c "import sys, json; print(json.load(sys.stdin).get('status', 'unknown'))" 2>/dev/null || echo "unknown")
      echo "  Status: $STATUS"
      if [[ "$STATUS" == "done" || "$STATUS" == "error" ]]; then
        break
      fi
      sleep 5
    done
    echo ""
  done
done

echo "Reentrenamiento completado. Verifica con:"
echo "  psql -c \"SELECT model_name, method, COUNT(*) FROM model_shap_importance WHERE model_name IN ('lstm','gru') GROUP BY 1,2\""
