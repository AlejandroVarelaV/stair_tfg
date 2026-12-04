#!/usr/bin/env bash
# scripts/monthly_retrain.sh
#
# Orquestador del reentreno MENSUAL de los 80 modelos públicos STAIR.
# Lanza scripts/monthly_retrain.py (que sostiene el advisory lock de sesión
# durante las 9 fases — ver ese fichero para el porqué de que el lock viva
# en Python, no aquí) con nice -n 19, captura el log, y notifica por
# Telegram en tres casos: éxito, aborto sin entrenar (lock/gate) y fallo a
# mitad de fase.
#
# ESTE SCRIPT NO TOMA NINGÚN LOCK. Orquesta, registra y notifica — nada más.
#
# `docker compose run --rm`, NO `docker exec` en stair-worker-1:
#   El worker productivo tiene restart: unless-stopped. Un `docker exec` de
#   varias horas muere si el worker se reinicia (deploy, OOM-kill, update de
#   imagen), y su memoria cuenta contra ESE contenedor — compitiendo con la
#   cola de jobs de usuario en el mismo cgroup. `docker compose run --rm`
#   lanza un contenedor EFÍMERO propio, con los mismos volúmenes y entorno
#   que el servicio "worker" (definidos una vez en docker-compose.yml, no
#   duplicados aquí), que sobrevive a los reinicios del worker productivo y
#   se borra solo al terminar (--rm). La exclusión mutua no se ve afectada:
#   el lock es de base de datos (advisory lock de Postgres), no sabe ni le
#   importa en qué contenedor corre cada lado — ver scripts/retrain_lock.py.
#
# REQUISITOS previos en $HOME/stair/.env (mismos que el cron diario):
#   TELEGRAM_BOT_TOKEN=<token del bot>
#   TELEGRAM_CHAT_ID=<chat o canal destino>
#   RETRAIN_HEALTHCHECK_URL=<URL base del check de este job, sin /start ni /fail>
#
# INSTALAR EN CRON (ejemplo: día 2 de cada mes, 03:00 UTC — después del
# cierre NYSE y del pipeline diario 22:00 UTC del día 1):
#   0 3 2 * * $HOME/stair/scripts/monthly_retrain.sh \
#             >> $HOME/stair/logs/monthly_retrain_cron.log 2>&1
#
# PROBAR MANUALMENTE (ver sección al final del fichero).

set -uo pipefail

# ──────────────────────────────────────────────────────────────────────────────
# VARIABLES GLOBALES
# ──────────────────────────────────────────────────────────────────────────────
ENV_FILE="$HOME/stair/.env"
COMPOSE_DIR="$HOME/stair"
LOG_DIR="$HOME/stair/logs"
TIMESTAMP=$(date -u +%Y%m%d_%H%M%S)
LOG_FILE="${LOG_DIR}/monthly_retrain_${TIMESTAMP}.log"

COMPOSE_SERVICE="worker"  # servicio en docker-compose.yml — contenedor productivo: stair-worker-1
LOG_RETENTION_DAYS=90  # el reentreno es mensual: conservar ~3 ciclos de log

# ──────────────────────────────────────────────────────────────────────────────
# CARGAR CREDENCIALES desde $HOME/stair/.env
# Igual que scripts/daily_pipeline_cron.sh: solo las 3 vars de notificación,
# nunca se sourcea el .env completo en este proceso.
# ──────────────────────────────────────────────────────────────────────────────
if [[ ! -f "$ENV_FILE" ]]; then
    echo "[ERROR] Fichero de credenciales no encontrado: $ENV_FILE" >&2
    exit 1
fi

get_env_var() {
    grep -E "^${1}=" "$ENV_FILE" | head -1 | cut -d= -f2- \
        | sed "s/^['\"]//;s/['\"]$//"
}

TELEGRAM_BOT_TOKEN=$(get_env_var "TELEGRAM_BOT_TOKEN")
TELEGRAM_CHAT_ID=$(get_env_var "TELEGRAM_CHAT_ID")
RETRAIN_HEALTHCHECK_URL=$(get_env_var "RETRAIN_HEALTHCHECK_URL")

MISSING_VARS=()
[[ -z "$TELEGRAM_BOT_TOKEN" ]] && MISSING_VARS+=("TELEGRAM_BOT_TOKEN")
[[ -z "$TELEGRAM_CHAT_ID"   ]] && MISSING_VARS+=("TELEGRAM_CHAT_ID")
[[ -z "$RETRAIN_HEALTHCHECK_URL"    ]] && MISSING_VARS+=("RETRAIN_HEALTHCHECK_URL")

if [[ ${#MISSING_VARS[@]} -gt 0 ]]; then
    echo "[ERROR] Variables faltantes en $ENV_FILE: ${MISSING_VARS[*]}" >&2
    exit 1
fi

notify_telegram() {
    local mensaje="$1"
    curl -s -o /dev/null -m 15 \
        -X POST "https://api.telegram.org/bot${TELEGRAM_BOT_TOKEN}/sendMessage" \
        --data-urlencode "chat_id=${TELEGRAM_CHAT_ID}" \
        --data-urlencode "text=${mensaje}" \
        || true
}

mkdir -p "$LOG_DIR"

echo "[$(date -u '+%Y-%m-%d %H:%M:%S UTC')] === Iniciando reentreno mensual STAIR ===" \
    | tee -a "$LOG_FILE"

# ──────────────────────────────────────────────────────────────────────────────
# PING DE INICIO a healthchecks.io
# ──────────────────────────────────────────────────────────────────────────────
curl -s -o /dev/null -m 10 "${RETRAIN_HEALTHCHECK_URL}/start" || true

# ──────────────────────────────────────────────────────────────────────────────
# EJECUTAR EL REENTRENO
# `docker compose run --rm` (NO `docker exec` en stair-worker-1 — ver
# cabecera del fichero: un exec de horas muere si el worker productivo se
# reinicia, y compite por memoria con la cola de jobs de usuario en el mismo
# contenedor). run --rm lanza un contenedor propio con los mismos volúmenes
# y entorno que el servicio "worker" de docker-compose.yml, y se borra solo
# al terminar. nice -n 19: el reentreno es batch, no debe robar CPU a
# peticiones HTTP en vivo en un droplet de 2 vCPU. El propio
# monthly_retrain.py sostiene el advisory lock durante todo el proceso (una
# sola sesión — ver scripts/retrain_lock.py); el lock no sabe ni le importa
# en qué contenedor corre cada lado.
# ──────────────────────────────────────────────────────────────────────────────
echo "[$(date -u '+%Y-%m-%d %H:%M:%S UTC')] Lanzando monthly_retrain.py via docker compose run --rm (nice -n 19)..." \
    | tee -a "$LOG_FILE"

(cd "$COMPOSE_DIR" && docker compose run --rm --no-deps \
    -e PREFECT_API_URL="" \
    "$COMPOSE_SERVICE" \
    sh -c 'nice -n 19 python scripts/monthly_retrain.py') \
    >> "$LOG_FILE" 2>&1
RETRAIN_EXIT=$?

echo "[$(date -u '+%Y-%m-%d %H:%M:%S UTC')] monthly_retrain.py terminado — exit code: ${RETRAIN_EXIT}" \
    | tee -a "$LOG_FILE"

# ──────────────────────────────────────────────────────────────────────────────
# PARSEAR EL RESULTADO
# monthly_retrain.py siempre imprime una línea final:
#   [MONTHLY_RETRAIN_RESULT] status=OK ...
#   [MONTHLY_RETRAIN_RESULT] status=FAILED phase=<FASE> reason='...'
# Se busca la ÚLTIMA ocurrencia (por si alguna fase logueara ese literal en
# otro contexto, aunque no debería).
# ──────────────────────────────────────────────────────────────────────────────
RESULT_LINE=$(grep "\[MONTHLY_RETRAIN_RESULT\]" "$LOG_FILE" | tail -1)
RESULT_STATUS=""
RESULT_PHASE=""
RESULT_REASON=""

if [[ -n "$RESULT_LINE" ]]; then
    if [[ "$RESULT_LINE" == *"status=OK"* ]]; then
        RESULT_STATUS="OK"
    elif [[ "$RESULT_LINE" == *"status=FAILED"* ]]; then
        RESULT_STATUS="FAILED"
        RESULT_PHASE=$(echo "$RESULT_LINE" | grep -oE "phase=[A-Z_]+" | cut -d= -f2)
        RESULT_REASON=$(echo "$RESULT_LINE" | grep -oE "reason=.*" | cut -d= -f2-)
    fi
fi

echo "[RESULT] status=${RESULT_STATUS:-<sin línea de resultado>} phase=${RESULT_PHASE} " \
    | tee -a "$LOG_FILE"

# ──────────────────────────────────────────────────────────────────────────────
# DECIDIR Y NOTIFICAR (tres casos, igual que el cron diario)
# ──────────────────────────────────────────────────────────────────────────────
if [[ $RETRAIN_EXIT -eq 0 && "$RESULT_STATUS" == "OK" ]]; then
    # ── ÉXITO ──────────────────────────────────────────────────────────────
    curl -s -o /dev/null -m 10 "$RETRAIN_HEALTHCHECK_URL" || true
    MENSAJE="✅ STAIR reentreno mensual OK — $(date -u '+%Y-%m-%d'). Log: ${LOG_FILE}"
    echo "[OK] Reentreno mensual completado." | tee -a "$LOG_FILE"
    EXIT_CODE=0

elif [[ "$RESULT_PHASE" == "LOCK" || "$RESULT_PHASE" == "GATE" ]]; then
    # ── ABORTO LIMPIO (sin entrenar, sin tocar nada) ─────────────────────────
    # Aviso, pero NO se dispara /fail en healthchecks: no es un fallo del
    # sistema, es una decisión de seguridad (lock ocupado o datos viejos).
    # La ausencia del ping de éxito ya deja constancia en el dashboard.
    MENSAJE="⚠️ STAIR reentreno mensual ABORTADO (${RESULT_PHASE}) — sin entrenar. ${RESULT_REASON}. Log: ${LOG_FILE}"
    echo "[ABORT] Fase ${RESULT_PHASE}: ${RESULT_REASON}" | tee -a "$LOG_FILE"
    EXIT_CODE=0

else
    # ── FALLO A MITAD DE FASE ────────────────────────────────────────────────
    curl -s -o /dev/null -m 10 "${RETRAIN_HEALTHCHECK_URL}/fail" || true
    MENSAJE="🔴 STAIR reentreno mensual FALLO (fase: ${RESULT_PHASE:-desconocida}) — ${RESULT_REASON:-ver log}. Log: ${LOG_FILE}"
    echo "[ERROR] Fallo en fase ${RESULT_PHASE:-desconocida}: ${RESULT_REASON:-ver log}" | tee -a "$LOG_FILE"
    EXIT_CODE=1
fi

notify_telegram "$MENSAJE"
echo "[$(date -u '+%Y-%m-%d %H:%M:%S UTC')] Telegram enviado: ${MENSAJE}" \
    | tee -a "$LOG_FILE"

# ──────────────────────────────────────────────────────────────────────────────
# LIMPIEZA: borrar logs de reentreno mensual con más de 90 días
# ──────────────────────────────────────────────────────────────────────────────
find "$LOG_DIR" -maxdepth 1 -name "monthly_retrain_*.log" \
    -mtime "+${LOG_RETENTION_DAYS}" -delete 2>/dev/null || true

echo "[$(date -u '+%Y-%m-%d %H:%M:%S UTC')] === Script finalizado (exit ${EXIT_CODE}) ===" \
    | tee -a "$LOG_FILE"

exit $EXIT_CODE

# ══════════════════════════════════════════════════════════════════════════════
# GUÍA PARA PROBAR MANUALMENTE EN EL DROPLET (antes de activar cron)
# ══════════════════════════════════════════════════════════════════════════════
#
# 1. DRY-RUN CON docker compose run --rm (sin pasar por este .sh, sin
#    Telegram, para ver el comportamiento de las 9 fases sin escribir nada.
#    Mismos volúmenes/entorno que el worker productivo, contenedor propio):
#      cd $HOME/stair && docker compose run --rm worker \
#          sh -c 'python scripts/monthly_retrain.py --dry-run'
#
# 2. VERIFICAR CREDENCIALES (sin ejecutar el reentreno):
#      grep -E '^(TELEGRAM_BOT_TOKEN|TELEGRAM_CHAT_ID|RETRAIN_HEALTHCHECK_URL)=' \
#          $HOME/stair/.env
#
# 3. DRY-RUN COMPLETO VÍA ESTE SCRIPT (edita temporalmente el `docker
#    compose run` de arriba para añadir --dry-run, o exporta una var y añade
#    el flag condicionalmente — no se automatiza aquí para no arriesgar un
#    --dry-run que se quede fijo en cron por error de configuración):
#      $HOME/stair/scripts/monthly_retrain.sh
#
# 4. VERIFICAR EL LOG GENERADO:
#      ls -lh $HOME/stair/logs/monthly_retrain_*.log | tail -3
#      tail -50 $HOME/stair/logs/monthly_retrain_<timestamp>.log
#
# 5. COMPROBAR EL EXIT CODE:
#      echo $?    # 0 = éxito o aborto limpio (lock/gate), 1 = fallo real
#
# 6. VERIFICAR LA PROMOCIÓN (0 divergencias, criterio de aceptación Fase 5):
#      cd $HOME/stair && docker compose run --rm worker sh -c \
#          'python -c "
#      from sqlalchemy import create_engine
#      import scripts.monthly_retrain as m
#      engine = create_engine(m.DB_URL, pool_pre_ping=True)
#      d = m.verify_promotion_matches_disk(engine, m.MODEL_DIR)
#      print(f\"divergencias: {len(d)}\"); [print(\" -\", x) for x in d]
#      "'
#
# 7. INSTALAR EN CRON (solo cuando el dry-run y una ejecución real de
#    prueba sean satisfactorios):
#      crontab -e
#      0 3 2 * * $HOME/stair/scripts/monthly_retrain.sh >> $HOME/stair/logs/monthly_retrain_cron.log 2>&1
#
# NOTA sobre el lock: si al ejecutar este script un job de usuario está
# corriendo en stair-worker-1 (LSTM/GRU largo), monthly_retrain.py
# reintentará el lock cada 60s hasta 30 min antes de abortar — es normal
# ver varias líneas "[FASE 1] Lock ocupado..." en el log en ese caso.
