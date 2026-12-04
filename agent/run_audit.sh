#!/usr/bin/env bash
# agent/run_audit.sh
#
# Orquesta el ciclo completo del agente de auditoría de stair-tfg.me:
# collect -> audit -> report -> diff, con guarda de concurrencia (flock),
# guarda de frecuencia (MIN_DAYS), tope diario de intentos de audit, guarda de
# coste (recolección mínima), notificación por Telegram y ping a healthchecks.io.
#
# No modifica collect/, audit.py ni report.py: sólo los invoca vía cli.py.
#
# USO:
#   ./run_audit.sh            # respeta la guarda de frecuencia y el tope diario
#   ./run_audit.sh --force    # se salta ambas (el intento se registra igualmente)
#
# TOPE DIARIO DE INTENTOS (runs/.audit_attempts):
#   Cada invocación de `cli.py audit` puede emitir hasta MAX_ATTEMPTS (3) peticiones
#   facturadas. El coste se devenga al emitir la petición, así que el intento se
#   registra ANTES de lanzar audit, no al terminar: un crash duro (OOM, kill -9)
#   no puede saltárselo. .last_run sigue marcando sólo los ciclos completos.
#   Máximo MAX_AUDIT_ATTEMPTS_PER_DAY (2) invocaciones por día UTC: el intento
#   y, si falla, UN reintento. Al cambiar de día UTC el contador vuelve a 0, así
#   que un fallo persistente cuesta como mucho 2 invocaciones al día (y una
#   alerta de Telegram por cada una) hasta que alguien lo arregle.
#
# VARIABLES DE ENTORNO:
#   MIN_DAYS       días mínimos entre ejecuciones completas (default 7)
#   MAX_LOG_BYTES  tamaño máximo de agent/logs/audit.log antes de rotar (default 5 MiB)
#
# REQUISITOS en <raiz-repo>/.env (mismas credenciales que scripts/daily_pipeline_cron.sh,
# no se duplican aquí):
#   TELEGRAM_BOT_TOKEN=<token del bot>
#   TELEGRAM_CHAT_ID=<chat o canal destino>
#   AUDIT_HEALTHCHECK_URL=<URL base del check de este agente, sin /start ni /fail — opcional:
#                          si falta, se avisa en el log y se omiten los pings, sin fallar>
#
# INSTALAR EN CRON (ejemplo: una vez por semana, lunes 06:00 UTC):
#   0 6 * * 1 /ruta/al/repo/agent/run_audit.sh >> /ruta/al/repo/agent/logs/cron.log 2>&1

set -uo pipefail

# ──────────────────────────────────────────────────────────────────────────────
# RUTAS
# ──────────────────────────────────────────────────────────────────────────────
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR"

REPO_ROOT="$(dirname "$SCRIPT_DIR")"
ENV_FILE="$REPO_ROOT/.env"
PYTHON="$SCRIPT_DIR/.venv/bin/python"
RUNS_DIR="$SCRIPT_DIR/runs"
LOG_DIR="$SCRIPT_DIR/logs"
LOG_FILE="$LOG_DIR/audit.log"
LOCK_FILE="/tmp/stair_audit.lock"
LAST_RUN_FILE="$RUNS_DIR/.last_run"
ATTEMPTS_FILE="$RUNS_DIR/.audit_attempts"

MIN_DAYS="${MIN_DAYS:-7}"
MAX_LOG_BYTES="${MAX_LOG_BYTES:-5242880}"  # 5 MiB
MIN_PAGES=5
MAX_AUDIT_ATTEMPTS_PER_DAY=2  # intento + un reintento

FORCE=false
[[ "${1:-}" == "--force" ]] && FORCE=true

# ──────────────────────────────────────────────────────────────────────────────
# FUNCIONES
# ──────────────────────────────────────────────────────────────────────────────

# log <mensaje...> — imprime y añade al log con fecha en cada línea.
log() {
    echo "[$(date -u '+%Y-%m-%d %H:%M:%S UTC')] $*" | tee -a "$LOG_FILE"
}

# log_block <texto-multilinea> — igual que log() pero fecha cada línea del bloque
# (usado para volcar la salida de collect/audit/report/diff al log).
log_block() {
    local content="$1"
    [[ -z "$content" ]] && return 0
    while IFS= read -r line; do
        log "$line"
    done <<< "$content"
}

rotate_log_if_needed() {
    [[ -f "$LOG_FILE" ]] || return 0
    local size
    size=$(stat -c%s "$LOG_FILE" 2>/dev/null || echo 0)
    if (( size > MAX_LOG_BYTES )); then
        mv -f "$LOG_FILE" "${LOG_FILE}.1"
    fi
}

# ping_healthcheck <url> — hace GET y verifica que la respuesta sea HTTP 200.
# curl solo devuelve exit != 0 ante fallos de red/DNS, NUNCA ante un 401/404/500
# (esos son respuestas HTTP válidas para curl) — por eso hay que capturar el
# código con -w y comprobarlo explícitamente. Si no es 200, loguea AVISO NO
# ENTREGADO con código y cuerpo, y devuelve 1.
ping_healthcheck() {
    local url="$1"
    local response curl_exit http_code body
    response=$(curl -s -m 10 -w '\n%{http_code}' "$url" 2>&1)
    curl_exit=$?
    http_code="${response##*$'\n'}"
    body="${response%$'\n'*}"
    if [[ $curl_exit -ne 0 || "$http_code" != "200" ]]; then
        log "[AVISO NO ENTREGADO] Ping a healthchecks (${url}) — exit=${curl_exit} http_code=${http_code:-?} cuerpo=${body}"
        return 1
    fi
    return 0
}

# ping_healthcheck_if_configured <sufijo> — igual que ping_healthcheck pero no falla
# si AUDIT_HEALTHCHECK_URL no está definida: es opcional, así que simplemente se omite
# el ping en vez de abortar el ciclo (el aviso de que falta ya se logueó una vez al
# cargar las credenciales, no hace falta repetirlo en cada llamada).
ping_healthcheck_if_configured() {
    local suffix="${1:-}"
    [[ -z "$AUDIT_HEALTHCHECK_URL" ]] && return 0
    ping_healthcheck "${AUDIT_HEALTHCHECK_URL}${suffix}"
}

# notify_telegram <mensaje> — igual que ping_healthcheck pero para sendMessage:
# verifica HTTP 200 explícitamente en vez de fiarse del exit code de curl.
notify_telegram() {
    local mensaje="$1"
    local response curl_exit http_code body
    response=$(curl -s -m 15 -w '\n%{http_code}' \
        -X POST "https://api.telegram.org/bot${TELEGRAM_BOT_TOKEN}/sendMessage" \
        --data-urlencode "chat_id=${TELEGRAM_CHAT_ID}" \
        --data-urlencode "text=${mensaje}" \
        2>&1)
    curl_exit=$?
    http_code="${response##*$'\n'}"
    body="${response%$'\n'*}"
    if [[ $curl_exit -ne 0 || "$http_code" != "200" ]]; then
        log "[AVISO NO ENTREGADO] Telegram sendMessage — exit=${curl_exit} http_code=${http_code:-?} cuerpo=${body}"
        return 1
    fi
    log "Telegram enviado (HTTP 200)."
    return 0
}

# fail <motivo> — loguea, pinga /fail, notifica y sale con 1. NO toca .last_run:
# una ejecución fallida puede reintentarse en el siguiente disparo de cron, dentro
# del tope diario de intentos de audit (ver cabecera).
fail() {
    local motivo="$1"
    log "[ERROR] ${motivo}"
    ping_healthcheck_if_configured "/fail" || true
    notify_telegram "🔴 STAIR audit agent FALLO — ${motivo}.${RETRY_NOTE:-} Log: ${LOG_FILE}" || true
    exit 1
}

# audit_attempts_on <AAAA-MM-DD> — número de invocaciones de audit registradas ese día UTC.
audit_attempts_on() {
    [[ -f "$ATTEMPTS_FILE" ]] || { echo 0; return 0; }
    grep -c "^${1} " "$ATTEMPTS_FILE" || true
}

# record_audit_attempt — añade "<día UTC> <hora UTC> <run>" y lo fuerza a disco
# antes de que exista la petición facturada.
record_audit_attempt() {
    printf '%s %s\n' "$(date -u '+%Y-%m-%d %H:%M:%S')" "$(basename "$RUN_DIR")" >> "$ATTEMPTS_FILE" || return 1
    sync "$ATTEMPTS_FILE" 2>/dev/null || true
}

# ──────────────────────────────────────────────────────────────────────────────
# GUARDA DE CONCURRENCIA (flock)
# Si ya hay una ejecución en curso, salimos con éxito y sin ruido: nada de log,
# nada de Telegram, nada de healthchecks. Debe poder dispararse con frecuencia
# sin generar ruido de monitorización.
# ──────────────────────────────────────────────────────────────────────────────
exec 9>"$LOCK_FILE"
if ! flock -n 9; then
    exit 0
fi

mkdir -p "$LOG_DIR" "$RUNS_DIR"
rotate_log_if_needed

# ──────────────────────────────────────────────────────────────────────────────
# GUARDA DE FRECUENCIA
# ──────────────────────────────────────────────────────────────────────────────
if [[ "$FORCE" == false && -f "$LAST_RUN_FILE" ]]; then
    LAST_RUN_EPOCH=$(stat -c%Y "$LAST_RUN_FILE" 2>/dev/null || echo 0)
    NOW_EPOCH=$(date -u +%s)
    AGE_DAYS=$(( (NOW_EPOCH - LAST_RUN_EPOCH) / 86400 ))
    if (( AGE_DAYS < MIN_DAYS )); then
        log "Guarda de frecuencia: última ejecución hace ${AGE_DAYS}d (< ${MIN_DAYS}d). Salgo sin hacer nada."
        exit 0
    fi
fi

# ──────────────────────────────────────────────────────────────────────────────
# TOPE DIARIO DE INTENTOS DE AUDIT
# Va antes de collect para no recolectar un bundle que no se va a auditar.
# ──────────────────────────────────────────────────────────────────────────────
if [[ "$FORCE" == false ]]; then
    TODAY_UTC=$(date -u +%Y-%m-%d)
    ATTEMPTS_TODAY=$(audit_attempts_on "$TODAY_UTC")
    if (( ATTEMPTS_TODAY >= MAX_AUDIT_ATTEMPTS_PER_DAY )); then
        log "Tope diario: ${ATTEMPTS_TODAY} intentos de audit hoy (${TODAY_UTC} UTC, máx ${MAX_AUDIT_ATTEMPTS_PER_DAY}). Salgo sin hacer nada; se reintenta a partir de las 00:00 UTC."
        exit 0
    fi
fi

# ──────────────────────────────────────────────────────────────────────────────
# CREDENCIALES desde <raiz-repo>/.env (compartidas con daily_pipeline_cron.sh)
# ──────────────────────────────────────────────────────────────────────────────
if [[ ! -f "$ENV_FILE" ]]; then
    log "[ERROR] Fichero de credenciales no encontrado: $ENV_FILE"
    exit 1
fi

get_env_var() {
    grep -E "^${1}=" "$ENV_FILE" | head -1 | cut -d= -f2- \
        | sed "s/^['\"]//;s/['\"]$//"
}

# Si ya vienen exportadas en el entorno (p.ej. para pruebas manuales), se
# respetan tal cual y no se leen del .env — así no hace falta tocar el .env
# de la raíz para probar con credenciales distintas.
TELEGRAM_BOT_TOKEN="${TELEGRAM_BOT_TOKEN:-$(get_env_var "TELEGRAM_BOT_TOKEN")}"
TELEGRAM_CHAT_ID="${TELEGRAM_CHAT_ID:-$(get_env_var "TELEGRAM_CHAT_ID")}"
AUDIT_HEALTHCHECK_URL="${AUDIT_HEALTHCHECK_URL:-$(get_env_var "AUDIT_HEALTHCHECK_URL")}"

MISSING_VARS=()
[[ -z "$TELEGRAM_BOT_TOKEN" ]] && MISSING_VARS+=("TELEGRAM_BOT_TOKEN")
[[ -z "$TELEGRAM_CHAT_ID"   ]] && MISSING_VARS+=("TELEGRAM_CHAT_ID")
if [[ ${#MISSING_VARS[@]} -gt 0 ]]; then
    log "[ERROR] Variables faltantes en $ENV_FILE: ${MISSING_VARS[*]}"
    exit 1
fi
if [[ -z "$AUDIT_HEALTHCHECK_URL" ]]; then
    log "[AVISO] AUDIT_HEALTHCHECK_URL no definida en $ENV_FILE — se omitirán los pings a healthchecks.io."
fi

# ──────────────────────────────────────────────────────────────────────────────
# INICIO DEL CICLO
# ──────────────────────────────────────────────────────────────────────────────
log "=== Iniciando ciclo de auditoría STAIR ==="
NOTIFY_FAILED=false
ping_healthcheck_if_configured "/start" || NOTIFY_FAILED=true

# ── 1) COLLECT ───────────────────────────────────────────────────────────────
log "Ejecutando collect..."
COLLECT_OUTPUT=$("$PYTHON" cli.py collect 2>&1)
COLLECT_EXIT=$?
log_block "$COLLECT_OUTPUT"

if [[ $COLLECT_EXIT -ne 0 ]]; then
    fail "collect terminó con exit code ${COLLECT_EXIT}"
fi

BUNDLE_PATH=$(echo "$COLLECT_OUTPUT" | grep "Bundle escrito en" | sed 's/^Bundle escrito en //')
PAGE_COUNT=$(echo "$COLLECT_OUTPUT" | grep "Paginas recolectadas:" | sed 's/^Paginas recolectadas: //')

if [[ -z "$BUNDLE_PATH" || -z "$PAGE_COUNT" ]]; then
    fail "no se pudo determinar el bundle o el recuento de páginas tras collect"
fi

RUN_DIR="$(cd "$(dirname "$BUNDLE_PATH")" && pwd)"
log "Run: $(basename "$RUN_DIR") — ${PAGE_COUNT} páginas recolectadas."

# ── GUARDA DE COSTE: recolección insuficiente (sitio caído, bloqueado, etc.) ──
# Abortamos ANTES de llamar a la API del auditor: un sitio caído no debe gastar
# una auditoría ni ensuciar el historial del diff con un backlog sobre un
# bundle vacío.
if (( PAGE_COUNT < MIN_PAGES )); then
    log "[AVISO] Sólo ${PAGE_COUNT} páginas recolectadas (mínimo ${MIN_PAGES}). Abortando antes de audit."
    ping_healthcheck_if_configured "/fail" || true
    notify_telegram "⚠️ STAIR audit agent — sólo ${PAGE_COUNT} páginas recolectadas (mínimo ${MIN_PAGES}), posible caída del sitio. Auditoría abortada antes de llamar a la API, no se ha tocado el diff. Run: $(basename "$RUN_DIR"). Log: ${LOG_FILE}" || true
    exit 1
fi

# ── 2) AUDIT ─────────────────────────────────────────────────────────────────
# El intento se registra antes de lanzar audit: si no se puede registrar, no se
# llama a la API (fallo cerrado).
record_audit_attempt || fail "no se pudo escribir ${ATTEMPTS_FILE}; audit no se lanza para no gastar sin registro"
ATTEMPTS_NOW=$(audit_attempts_on "$(date -u +%Y-%m-%d)")
if (( ATTEMPTS_NOW >= MAX_AUDIT_ATTEMPTS_PER_DAY )); then
    RETRY_NOTE=" Intento ${ATTEMPTS_NOW}/${MAX_AUDIT_ATTEMPTS_PER_DAY} de hoy: no habrá más reintentos hasta las 00:00 UTC."
else
    RETRY_NOTE=" Intento ${ATTEMPTS_NOW}/${MAX_AUDIT_ATTEMPTS_PER_DAY} de hoy: se reintentará en el próximo disparo de cron."
fi
log "Intento de audit registrado (${ATTEMPTS_NOW}/${MAX_AUDIT_ATTEMPTS_PER_DAY} hoy, UTC)."
log "Ejecutando audit sobre $(basename "$RUN_DIR")..."
AUDIT_OUTPUT=$("$PYTHON" cli.py audit "$RUN_DIR" 2>&1)
AUDIT_EXIT=$?
log_block "$AUDIT_OUTPUT"
[[ $AUDIT_EXIT -ne 0 ]] && fail "audit terminó con exit code ${AUDIT_EXIT}"

# ── 3) REPORT ────────────────────────────────────────────────────────────────
log "Ejecutando report sobre $(basename "$RUN_DIR")..."
REPORT_OUTPUT=$("$PYTHON" cli.py report "$RUN_DIR" 2>&1)
REPORT_EXIT=$?
log_block "$REPORT_OUTPUT"
[[ $REPORT_EXIT -ne 0 ]] && fail "report terminó con exit code ${REPORT_EXIT}"

# ── 4) DIFF contra el último run VÁLIDO anterior ────────────────────────────
# Un run con validacion_fallida (findings.json truncado o rechazado) no es
# referencia: se sigue buscando hacia atrás, por nombre de carpeta (timestamp
# ordenable), hasta el último válido. La validez la decide diff.is_valid_run,
# la misma regla que usan los recorridos hacia atrás dentro de diff.py.
run_is_valid() {
    "$PYTHON" -c 'import pathlib, sys, diff; sys.exit(0 if diff.is_valid_run(pathlib.Path(sys.argv[1])) else 1)' "$1"
}

PREV_RUN=""
SKIPPED_INVALID=0
for d in $(ls -1 "$RUNS_DIR" 2>/dev/null | sort -r); do
    candidate="$RUNS_DIR/$d"
    [[ "$d" < "$(basename "$RUN_DIR")" ]] || continue
    [[ -f "$candidate/findings.json" ]] || continue
    if ! run_is_valid "$candidate"; then
        SKIPPED_INVALID=$((SKIPPED_INVALID + 1))
        continue
    fi
    PREV_RUN="$candidate"
    break
done
(( SKIPPED_INVALID > 0 )) && log "Ignorados ${SKIPPED_INVALID} run(s) anteriores con validacion_fallida al buscar el run de referencia."

# Si el run ACTUAL tiene validacion_fallida no se genera diff.json: un hueco que
# los recorridos hacia atrás ya manejan (hay runs sin diff.json), y el siguiente
# run válido se compara directamente con PREV_RUN.
# DIFF_STATUS: ran | first | no_valid_prev | skipped_invalid
if ! run_is_valid "$RUN_DIR"; then
    DIFF_STATUS=skipped_invalid
    log "El run actual tiene validacion_fallida — no se genera diff (no debe servir de referencia)."
elif [[ -n "$PREV_RUN" ]]; then
    log "Ejecutando diff contra $(basename "$PREV_RUN")..."
    DIFF_OUTPUT=$("$PYTHON" cli.py diff "$RUN_DIR" "$PREV_RUN" 2>&1)
    DIFF_EXIT=$?
    log_block "$DIFF_OUTPUT"
    [[ $DIFF_EXIT -ne 0 ]] && fail "diff terminó con exit code ${DIFF_EXIT}"
    DIFF_STATUS=ran
elif (( SKIPPED_INVALID > 0 )); then
    DIFF_STATUS=no_valid_prev
    log "No hay ejecución anterior VÁLIDA (${SKIPPED_INVALID} con validacion_fallida) — se omite el diff."
else
    DIFF_STATUS=first
    log "No hay ejecución anterior con findings.json — se omite el diff."
fi

# ── 5) MARCAR ÉXITO ──────────────────────────────────────────────────────────
touch "$LAST_RUN_FILE"

# ── 6) MENSAJE DE TELEGRAM (estado + top 3 por score + recuento del diff) ────
MENSAJE=$("$PYTHON" - "$RUN_DIR" "$PAGE_COUNT" "$DIFF_STATUS" "$(basename "${PREV_RUN:-}")" "$SKIPPED_INVALID" <<'PYEOF'
import json
import pathlib
import sys

run_dir = pathlib.Path(sys.argv[1])
page_count = sys.argv[2]
diff_status = sys.argv[3]
prev_run = sys.argv[4]
skipped_invalid = int(sys.argv[5])

findings = json.loads((run_dir / "findings.json").read_text())
hallazgos = findings.get("hallazgos", [])
validacion_fallida = bool(findings.get("validacion_fallida"))

lines = []
if validacion_fallida:
    lines.append("⚠️ VALIDACIÓN FALLIDA en la respuesta del auditor — revisar findings.json manualmente.")

lines.append(
    f"✅ STAIR audit agent OK — run {run_dir.name} ({page_count} páginas, {len(hallazgos)} hallazgos)."
)

top3 = sorted(hallazgos, key=lambda h: h.get("score", 0), reverse=True)[:3]
if top3:
    lines.append("Top 3 por score:")
    for h in top3:
        lines.append(f"  [{h.get('score')}] {h.get('id')} — {h.get('titulo')}")

if diff_status == "ran" and (run_dir / "diff.json").exists():
    diff = json.loads((run_dir / "diff.json").read_text())
    nuevos = len(diff.get("nuevos", []))
    resueltos = len(diff.get("resueltos", []))
    persistentes = len(diff.get("persistentes", []))
    lines.append(
        f"Diff vs {diff.get('run_anterior')}: {nuevos} nuevos, {resueltos} resueltos, {persistentes} persistentes."
    )
    if skipped_invalid:
        lines.append(f"({skipped_invalid} run(s) intermedios con validación fallida ignorados en la comparación.)")
elif diff_status == "skipped_invalid":
    referencia = f"contra {prev_run}" if prev_run else "sin referencia anterior válida"
    lines.append(
        "Diff NO generado: este run tiene validación fallida y no se compara con nada ni servirá de "
        f"referencia. El próximo run válido se comparará {referencia}."
    )
elif diff_status == "no_valid_prev":
    lines.append(
        f"Sin diff: no hay ejecución anterior válida ({skipped_invalid} con validación fallida ignoradas)."
    )
else:
    lines.append("Sin ejecución anterior para comparar (primer run).")

print("\n".join(lines))
PYEOF
)

notify_telegram "$MENSAJE" || NOTIFY_FAILED=true

# ── 7) PING DE ÉXITO A healthchecks.io ───────────────────────────────────────
ping_healthcheck_if_configured "" || NOTIFY_FAILED=true

log "=== Ciclo de auditoría finalizado con éxito (run $(basename "$RUN_DIR")) ==="

if [[ "$NOTIFY_FAILED" == true ]]; then
    log "[ERROR] El ciclo de auditoría se completó pero alguna notificación (Telegram/healthchecks) no se entregó — ver AVISO NO ENTREGADO arriba."
    exit 1
fi

exit 0
