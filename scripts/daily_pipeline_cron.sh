#!/usr/bin/env bash
# scripts/daily_pipeline_cron.sh
#
# Orquestador del pipeline diario STAIR para cron en el droplet.
# Ejecuta el pipeline via Docker, verifica la BD, notifica por Telegram
# y hace ping a healthchecks.io para monitorización de disponibilidad.
#
# REQUISITOS previos en $HOME/stair/.env:
#   TELEGRAM_BOT_TOKEN=<token del bot>
#   TELEGRAM_CHAT_ID=<chat o canal destino>
#   HEALTHCHECK_URL=<URL base del check, sin /start ni /fail>
#
# INSTALAR EN CRON (ejemplo: 22:00 UTC, tras cierre NYSE, días laborables):
#   0 22 * * 1-5 $HOME/stair/scripts/daily_pipeline_cron.sh \
#                >> $HOME/stair/logs/cron.log 2>&1
#
# PROBAR MANUALMENTE (ver sección al final del fichero).

# -u  : variables no definidas → error inmediato
# -o pipefail : fallo en cualquier tramo de un pipe → fallo del pipe completo
# Sin -e : gestionamos nosotros cada fallo, no abortamos automáticamente
set -uo pipefail

# ──────────────────────────────────────────────────────────────────────────────
# VARIABLES GLOBALES
# ──────────────────────────────────────────────────────────────────────────────
ENV_FILE="$HOME/stair/.env"
LOG_DIR="$HOME/stair/logs"
TIMESTAMP=$(date -u +%Y%m%d_%H%M%S)
LOG_FILE="${LOG_DIR}/pipeline_${TIMESTAMP}.log"

DOCKER_BACKEND="stair-backend-1"
DOCKER_POSTGRES="stair-postgres-1"
DB_USER="stair"
DB_NAME="market_data"

LOG_RETENTION_DAYS=30
# Tolerancia de días para considerar la fecha de BD "reciente" (festivos, fines de semana)
MAX_DATE_LAG_DAYS=4

# ──────────────────────────────────────────────────────────────────────────────
# CARGAR CREDENCIALES desde $HOME/stair/.env
# Solo extraemos las 3 vars de notificación; no sourciamos el .env completo
# para evitar contaminar el entorno del script con DATABASE_URL u otras.
# ──────────────────────────────────────────────────────────────────────────────
if [[ ! -f "$ENV_FILE" ]]; then
    echo "[ERROR] Fichero de credenciales no encontrado: $ENV_FILE" >&2
    exit 1
fi

# Extrae el valor de una variable de un fichero .env, eliminando comillas simples/dobles.
get_env_var() {
    grep -E "^${1}=" "$ENV_FILE" | head -1 | cut -d= -f2- \
        | sed "s/^['\"]//;s/['\"]$//"
}

TELEGRAM_BOT_TOKEN=$(get_env_var "TELEGRAM_BOT_TOKEN")
TELEGRAM_CHAT_ID=$(get_env_var "TELEGRAM_CHAT_ID")
HEALTHCHECK_URL=$(get_env_var "HEALTHCHECK_URL")

# Validar que las tres variables existen antes de continuar
MISSING_VARS=()
[[ -z "$TELEGRAM_BOT_TOKEN" ]] && MISSING_VARS+=("TELEGRAM_BOT_TOKEN")
[[ -z "$TELEGRAM_CHAT_ID"   ]] && MISSING_VARS+=("TELEGRAM_CHAT_ID")
[[ -z "$HEALTHCHECK_URL"    ]] && MISSING_VARS+=("HEALTHCHECK_URL")

if [[ ${#MISSING_VARS[@]} -gt 0 ]]; then
    echo "[ERROR] Variables faltantes en $ENV_FILE: ${MISSING_VARS[*]}" >&2
    exit 1
fi

# ──────────────────────────────────────────────────────────────────────────────
# FUNCIÓN: notify_telegram <mensaje>
# Envía texto plano a Telegram. Best-effort: el || true asegura que un fallo
# de red o token inválido nunca aborte el script.
# ──────────────────────────────────────────────────────────────────────────────
notify_telegram() {
    local mensaje="$1"
    curl -s -o /dev/null -m 15 \
        -X POST "https://api.telegram.org/bot${TELEGRAM_BOT_TOKEN}/sendMessage" \
        --data-urlencode "chat_id=${TELEGRAM_CHAT_ID}" \
        --data-urlencode "text=${mensaje}" \
        || true
}

# ──────────────────────────────────────────────────────────────────────────────
# PREPARAR DIRECTORIO DE LOGS
# ──────────────────────────────────────────────────────────────────────────────
mkdir -p "$LOG_DIR"

echo "[$(date -u '+%Y-%m-%d %H:%M:%S UTC')] === Iniciando pipeline diario STAIR ===" \
    | tee -a "$LOG_FILE"

# ──────────────────────────────────────────────────────────────────────────────
# PING DE INICIO a healthchecks.io
# Señaliza que el job arrancó. Si el ping de éxito no llega dentro del grace
# period configurado en healthchecks, éste enviará su propia alerta.
# ──────────────────────────────────────────────────────────────────────────────
curl -s -o /dev/null -m 10 "${HEALTHCHECK_URL}/start" || true

# ──────────────────────────────────────────────────────────────────────────────
# EJECUTAR EL PIPELINE
# stdout + stderr van al log con timestamp. Capturamos el exit code manualmente
# porque -e está desactivado.
# ──────────────────────────────────────────────────────────────────────────────
echo "[$(date -u '+%Y-%m-%d %H:%M:%S UTC')] Lanzando pipeline via Docker..." \
    | tee -a "$LOG_FILE"

docker exec \
    --env-file $HOME/stair/.env \
    -e PREFECT_API_URL="" \
    "$DOCKER_BACKEND" \
    sh -c 'python -m data_pipeline.flows.daily_pipeline --db-url "$DATABASE_URL"' \
    >> "$LOG_FILE" 2>&1
PIPELINE_EXIT=$?

echo "[$(date -u '+%Y-%m-%d %H:%M:%S UTC')] Pipeline terminado — exit code: ${PIPELINE_EXIT}" \
    | tee -a "$LOG_FILE"

# Detectar el estado final del FLOW de Prefect buscando explícitamente líneas
# "Flow run '<nombre>' - Finished in state X".
# Las tareas best-effort (GDELT, etc.) tienen "Task run '...'" — se ignoran
# aunque su traza contenga "Failed" o "FAILED" como texto libre.
FLOW_COMPLETED=false
FLOW_FAILED=false
if grep -qE "Flow run '[^']*' - Finished in state Completed" "$LOG_FILE"; then
    FLOW_COMPLETED=true
fi
if grep -qE "Flow run '[^']*' - Finished in state Failed" "$LOG_FILE"; then
    FLOW_FAILED=true
fi

# ──────────────────────────────────────────────────────────────────────────────
# VERIFICACIÓN POST-EJECUCIÓN: consultar la BD
# Obtenemos la última fila de market_features para SPY.
# psql -t -A devuelve filas sin cabeceras, columnas separadas por |, NULLs = "".
# ──────────────────────────────────────────────────────────────────────────────
echo "[$(date -u '+%Y-%m-%d %H:%M:%S UTC')] Verificando datos en BD..." \
    | tee -a "$LOG_FILE"

DB_RAW=$(docker exec "$DOCKER_POSTGRES" psql \
    -U "$DB_USER" -d "$DB_NAME" \
    -t -A \
    -c "SELECT date, adj_close, vix_close, news_sentiment_score, yield_spread_10y3m
        FROM market_features
        WHERE ticker='SPY'
        ORDER BY date DESC
        LIMIT 1;" \
    2>/dev/null || true)

echo "[BD] Última fila SPY: ${DB_RAW:-<vacío — BD inaccesible o sin datos>}" \
    | tee -a "$LOG_FILE"

# Parsear la salida: date|adj_close|vix_close|news_sentiment_score|yield_spread
ULTIMA_FECHA=""
ADJ_CLOSE=""
VIX=""
NEWS=""
MACRO=""

if [[ -n "$DB_RAW" ]]; then
    IFS='|' read -r ULTIMA_FECHA ADJ_CLOSE VIX NEWS MACRO <<< "$DB_RAW"
fi

# ──────────────────────────────────────────────────────────────────────────────
# VERIFICACIÓN: target_direction de la fila ANTERIOR a la última
# La fila de HOY (ULTIMA_FECHA) legítimamente no tiene target_direction todavía
# (necesita el log_return de mañana — shift(-1) en features.py — que no existe
# hasta la próxima corrida). No se comprueba. La fila de AYER SÍ debería haberse
# rellenado ya (esta corrida reprocesa varios días hacia atrás — ver
# INGEST_LOOKBACK_DAYS en daily_pipeline.py); si sigue en NaN, el reprocesado
# hacia atrás no está funcionando y es un fallo real, no un aviso.
# ──────────────────────────────────────────────────────────────────────────────
TARGET_DIR_PREV_FECHA=""
TARGET_DIR_PREV=""
if [[ -n "$ULTIMA_FECHA" ]]; then
    TD_RAW=$(docker exec "$DOCKER_POSTGRES" psql \
        -U "$DB_USER" -d "$DB_NAME" \
        -t -A \
        -c "SELECT date, target_direction
            FROM market_features
            WHERE ticker='SPY' AND date < '${ULTIMA_FECHA}'
            ORDER BY date DESC
            LIMIT 1;" \
        2>/dev/null || true)
    if [[ -n "$TD_RAW" ]]; then
        IFS='|' read -r TARGET_DIR_PREV_FECHA TARGET_DIR_PREV <<< "$TD_RAW"
    fi
fi

# ──────────────────────────────────────────────────────────────────────────────
# CRITERIO DE ÉXITO CRÍTICO
# El pipeline se considera válido si:
#   1. exit code == 0
#   2. El flow Prefect NO marcó Failed (y si hay señal explícita, está Completed)
#   3. adj_close no es nulo/vacío (hay precio)
#   4. La fecha es reciente (≤ MAX_DATE_LAG_DAYS días — tolera festivos/fines semana)
#   5. target_direction de la fila anterior a la última no es NULL/NaN
#      (si esa fila existe todavía — ver bloque de verificación arriba)
# ──────────────────────────────────────────────────────────────────────────────
FALLO=false
MOTIVOS_FALLO=()

if [[ $PIPELINE_EXIT -ne 0 ]]; then
    FALLO=true
    MOTIVOS_FALLO+=("exit_code=${PIPELINE_EXIT}")
fi

if [[ "$FLOW_FAILED" == true ]]; then
    FALLO=true
    MOTIVOS_FALLO+=("flow_state=Failed")
fi

if [[ -z "$ADJ_CLOSE" || "$ADJ_CLOSE" == "NULL" ]]; then
    FALLO=true
    if [[ -z "$DB_RAW" ]]; then
        MOTIVOS_FALLO+=("BD inaccesible o sin datos")
    else
        MOTIVOS_FALLO+=("adj_close=NULL")
    fi
fi

# target_direction NaN en la fila de AYER: fallo real (ver comentario arriba).
# Solo se evalúa si esa fila existe (BD con <2 filas → nada que comprobar aún).
if [[ -n "$TARGET_DIR_PREV_FECHA" ]]; then
    if [[ -z "$TARGET_DIR_PREV" || "$TARGET_DIR_PREV" == "NULL" || "$TARGET_DIR_PREV" == "NaN" ]]; then
        FALLO=true
        MOTIVOS_FALLO+=("target_direction NaN en ${TARGET_DIR_PREV_FECHA}")
    fi
fi

# Comprobar antigüedad de la fecha (psql devuelve ISO "YYYY-MM-DD", que date -d entiende).
# Si el parsing falla (formato inesperado), omitimos este criterio y logueamos aviso:
# no queremos un falso fallo causado por un epoch=0 (1970) que daría ~20000 días.
if [[ -n "$ULTIMA_FECHA" ]]; then
    ULTIMA_EPOCH=$(date -u -d "$ULTIMA_FECHA" +%s 2>/dev/null || true)
    if [[ -z "$ULTIMA_EPOCH" ]]; then
        echo "[AVISO] No se pudo parsear la fecha '${ULTIMA_FECHA}' — criterio de antigüedad omitido." \
            | tee -a "$LOG_FILE"
        DATE_DIFF_DAYS=0  # No penalizar; adj_close y exit code son los criterios que aplican
    else
        TODAY_EPOCH=$(date -u +%s)
        DATE_DIFF_DAYS=$(( (TODAY_EPOCH - ULTIMA_EPOCH) / 86400 ))

        if [[ $DATE_DIFF_DAYS -gt $MAX_DATE_LAG_DAYS ]]; then
            FALLO=true
            MOTIVOS_FALLO+=("fecha_antigua=${ULTIMA_FECHA} (${DATE_DIFF_DAYS}d)")
        fi
    fi
else
    # Sin fecha → BD vino vacía, ya marcado como fallo arriba
    DATE_DIFF_DAYS=999
fi

# ──────────────────────────────────────────────────────────────────────────────
# DEGRADACIÓN (informativo)
# Columnas best-effort que pueden ser NULL sin invalidar el pipeline.
# Se reportan en Telegram como aviso pero no afectan al exit code.
# VIX y News deberían estar disponibles el mismo día → su ausencia dispara
# el aviso ⚠️. Macro (yield_spread_10y3m, FRED) se trató antes como
# puramente informativo (nunca entraba en NULLS[]) asumiendo que su retraso
# de 1-2 días era "esperado" — ese supuesto es justo lo que escondió durante
# semanas el bug real de N1/N2/N3 (serie mensual mal configurada, excepción
# tragada, UPSERT que borraba el valor bueno anterior) detrás de un mensaje
# "✅ OK" que nunca mencionaba el problema. Macro entra ahora en NULLS[]
# igual que VIX/News: sigue sin ser fallo duro (EXIT_CODE sigue en 0), pero
# ya no puede quedar invisible dentro de un envío marcado como éxito total.
# [N4-3] Un umbral de fallo duro por racha de días NULL queda pendiente a
# propósito: con N2/N3 recién desplegados aún no sabemos cuál es el
# comportamiento "normal" — se revisará con ~1 mes de datos reales delante.
# ──────────────────────────────────────────────────────────────────────────────
NULLS=()
# psql -t -A devuelve cadena vacía "" para NULL y el valor numérico para datos reales.
# Un news_sentiment_score=0.0 legítimo llega como "0.0" (no vacío) → no se marca NULL.
# La guarda "== NULL" es defensiva por si algún driver devolviera la cadena literal "NULL".
# La guarda "== NaN" es la que importa de verdad: estas columnas son DOUBLE
# PRECISION y un NaN de coma flotante NO es NULL en Postgres — psql lo imprime
# literalmente como "NaN", así que sin esta comprobación el script llevaba
# siete semanas leyendo la columna con datos rotos y reportando ✅.
[[ -z "$VIX"   || "$VIX"   == "NULL" || "$VIX"   == "NaN" ]] && NULLS+=("VIX")
[[ -z "$NEWS"  || "$NEWS"  == "NULL" || "$NEWS"  == "NaN" ]] && NULLS+=("News")
[[ -z "$MACRO" || "$MACRO" == "NULL" || "$MACRO" == "NaN" ]] && NULLS+=("Macro")

# ──────────────────────────────────────────────────────────────────────────────
# DECIDIR Y NOTIFICAR
# ──────────────────────────────────────────────────────────────────────────────
if [[ "$FALLO" == false ]]; then

    # Ping de éxito a healthchecks (solo cuando lo crítico está OK)
    curl -s -o /dev/null -m 10 "$HEALTHCHECK_URL" || true

    if [[ ${#NULLS[@]} -eq 0 ]]; then
        # ── ÉXITO TOTAL ── (VIX, News y Macro ok) ────────────────────────────
        MENSAJE="✅ STAIR pipeline OK — ${ULTIMA_FECHA}. Precio: ${ADJ_CLOSE}, VIX: ok, News: ok, Macro: ok."
        echo "[OK] Éxito total." | tee -a "$LOG_FILE"
    else
        # ── ÉXITO CON DEGRADACIÓN ── (VIX, News y/o Macro ausentes) ──────────
        NULLS_STR=$(IFS=', '; echo "${NULLS[*]+"${NULLS[*]}"}")
        MENSAJE="⚠️ STAIR pipeline OK con avisos — ${ULTIMA_FECHA}. Precio: ${ADJ_CLOSE}. Fallos: ${NULLS_STR}."
        echo "[AVISO] Éxito con degradación: ${NULLS_STR}" | tee -a "$LOG_FILE"
    fi

    EXIT_CODE=0

else
    # ── FALLO ────────────────────────────────────────────────────────────────
    # /fail → aviso inmediato a healthchecks (la ausencia del ping de éxito ya
    # dispararía la alerta, pero /fail la acelera).
    curl -s -o /dev/null -m 10 "${HEALTHCHECK_URL}/fail" || true

    MOTIVOS_STR=$(IFS='; '; echo "${MOTIVOS_FALLO[*]+"${MOTIVOS_FALLO[*]}"}")
    MENSAJE="🔴 STAIR pipeline FALLO — ${MOTIVOS_STR}. Log: ${LOG_FILE}"
    echo "[ERROR] Fallo: ${MOTIVOS_STR}" | tee -a "$LOG_FILE"

    EXIT_CODE=1
fi

notify_telegram "$MENSAJE"
echo "[$(date -u '+%Y-%m-%d %H:%M:%S UTC')] Telegram enviado: ${MENSAJE}" \
    | tee -a "$LOG_FILE"

# ──────────────────────────────────────────────────────────────────────────────
# LIMPIEZA: borrar logs de pipeline con más de 30 días
# Best-effort: si falla (permisos, disco raro) no afecta al resultado.
# ──────────────────────────────────────────────────────────────────────────────
find "$LOG_DIR" -maxdepth 1 -name "pipeline_*.log" \
    -mtime "+${LOG_RETENTION_DAYS}" -delete 2>/dev/null || true

echo "[$(date -u '+%Y-%m-%d %H:%M:%S UTC')] === Script finalizado (exit ${EXIT_CODE}) ===" \
    | tee -a "$LOG_FILE"

exit $EXIT_CODE

# ══════════════════════════════════════════════════════════════════════════════
# GUÍA PARA PROBAR MANUALMENTE EN EL DROPLET (antes de activar cron)
# ══════════════════════════════════════════════════════════════════════════════
#
# 1. COPIAR EL SCRIPT AL DROPLET:
#      scp scripts/daily_pipeline_cron.sh <user>@<ip-droplet>:$HOME/stair/scripts/
#      ssh <user>@<ip-droplet> "chmod +x $HOME/stair/scripts/daily_pipeline_cron.sh"
#
# 2. AÑADIR LAS CREDENCIALES AL .env DEL DROPLET (solo la primera vez):
#      ssh <user>@<ip-droplet>
#      echo 'TELEGRAM_BOT_TOKEN=<tu-token>'  >> $HOME/stair/.env
#      echo 'TELEGRAM_CHAT_ID=<tu-chat-id>'  >> $HOME/stair/.env
#      echo 'HEALTHCHECK_URL=<url-sin-barra-final>' >> $HOME/stair/.env
#
# 3. VERIFICAR QUE LA CARGA DE CREDENCIALES FUNCIONA (sin ejecutar el pipeline):
#      grep -E '^(TELEGRAM_BOT_TOKEN|TELEGRAM_CHAT_ID|HEALTHCHECK_URL)=' \
#          $HOME/stair/.env
#
# 4. DRY-RUN DEL SCRIPT COMPLETO (ejecuta pipeline real, observa salida):
#      $HOME/stair/scripts/daily_pipeline_cron.sh
#      # Deberías ver:
#      #   - Mensajes de progreso en stdout
#      #   - Log en $HOME/stair/logs/pipeline_YYYYMMDD_HHMMSS.log
#      #   - Mensaje en Telegram
#      #   - Pings en el dashboard de healthchecks.io
#
# 5. VERIFICAR EL LOG GENERADO:
#      ls -lh $HOME/stair/logs/pipeline_*.log | tail -3
#      tail -30 $HOME/stair/logs/pipeline_<timestamp>.log
#
# 6. COMPROBAR EL EXIT CODE:
#      echo $?    # 0 = éxito, 1 = fallo
#
# 7. INSTALAR EN CRON (solo cuando el dry-run sea satisfactorio):
#      crontab -e
#      # Añadir (22:00 UTC, tras cierre NYSE, lunes a viernes):
#      0 22 * * 1-5 $HOME/stair/scripts/daily_pipeline_cron.sh >> $HOME/stair/logs/cron.log 2>&1
#
# NOTA: si el mercado no abrió ese día (festivo US), el pipeline correrá pero
# no habrá datos nuevos. El script lo acepta si la última fecha tiene ≤4 días
# de antigüedad, y enviará un ✅ o ⚠️ según el estado de VIX/News/Macro.
