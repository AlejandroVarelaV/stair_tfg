#!/usr/bin/env bash
# scripts/cleanup_old_models.sh
# Mueve .pkl antiguos a models/_archive/ conservando solo el más reciente
# por (ticker, granularity, horizon, model).
#
# Patrón esperado: SPY_daily_1d_baseline_mean_20260423_154508.pkl
# La clave es todo lo que precede al timestamp final (YYYYMMDD_HHMMSS).

set -uo pipefail

MODELS_DIR="${MODELS_DIR:-models}"
ARCHIVE_DIR="$MODELS_DIR/_archive"

if [[ ! -d "$MODELS_DIR" ]]; then
  echo "ERROR: directorio '$MODELS_DIR' no existe"
  echo "Ejecuta desde la raíz del proyecto (~/TFG/version_final)"
  exit 1
fi

# Contar antes
total_before=$(ls -1 "$MODELS_DIR"/*.pkl 2>/dev/null | wc -l)
echo "Archivos .pkl antes: $total_before"

if [[ $total_before -eq 0 ]]; then
  echo "No hay archivos .pkl en $MODELS_DIR — nada que limpiar."
  exit 0
fi

mkdir -p "$ARCHIVE_DIR"

# ─── Primera pasada: determinar el archivo más reciente por clave ─────────────
declare -A LATEST_FOR_KEY=()
declare -A LATEST_TS_FOR_KEY=()

for f in "$MODELS_DIR"/*.pkl; do
  [[ -f "$f" ]] || continue

  base=$(basename "$f" .pkl)

  # Extrae los dos últimos segmentos como timestamp: YYYYMMDD_HHMMSS
  # base = SPY_daily_1d_baseline_mean_20260423_154508
  time_part="${base##*_}"          # 154508
  without_time="${base%_*}"        # SPY_daily_1d_baseline_mean_20260423
  date_part="${without_time##*_}"  # 20260423
  key="${without_time%_*}"         # SPY_daily_1d_baseline_mean
  full_ts="${date_part}_${time_part}"

  # Validar que date_part tiene 8 dígitos (YYYYMMDD)
  if [[ ! "$date_part" =~ ^[0-9]{8}$ ]]; then
    echo "  AVISO: no se puede parsear timestamp en '$base' — ignorado"
    continue
  fi

  prev_ts="${LATEST_TS_FOR_KEY[$key]:-}"
  if [[ -z "$prev_ts" || "$full_ts" > "$prev_ts" ]]; then
    LATEST_TS_FOR_KEY[$key]="$full_ts"
    LATEST_FOR_KEY[$key]="$f"
  fi
done

echo "Claves únicas detectadas: ${#LATEST_FOR_KEY[@]}"

# ─── Segunda pasada: archivar los que no son el más reciente ─────────────────
moved=0
kept=0
skipped=0

for f in "$MODELS_DIR"/*.pkl; do
  [[ -f "$f" ]] || continue

  base=$(basename "$f" .pkl)
  time_part="${base##*_}"
  without_time="${base%_*}"
  date_part="${without_time##*_}"
  key="${without_time%_*}"

  if [[ ! "$date_part" =~ ^[0-9]{8}$ ]]; then
    echo "  AVISO: saltando '$base' (timestamp no reconocido)"
    skipped=$((skipped + 1))
    continue
  fi

  latest="${LATEST_FOR_KEY[$key]:-}"

  if [[ "$f" == "$latest" ]]; then
    kept=$((kept + 1))
  else
    mv "$f" "$ARCHIVE_DIR/"
    moved=$((moved + 1))
  fi
done

# ─── Resumen ─────────────────────────────────────────────────────────────────
total_after=$(ls -1 "$MODELS_DIR"/*.pkl 2>/dev/null | wc -l)

echo ""
echo "==========================================================="
echo "RESUMEN cleanup"
echo "==========================================================="
echo "Conservados (más reciente por clave): $kept"
echo "Archivados en $ARCHIVE_DIR:           $moved"
[[ $skipped -gt 0 ]] && echo "Saltados (timestamp inválido):        $skipped"
echo "Archivos .pkl después:                $total_after"
echo "==========================================================="

if [[ $total_after -gt 0 ]]; then
  echo ""
  echo "Modelos activos:"
  ls -1 "$MODELS_DIR"/*.pkl | sort
fi
