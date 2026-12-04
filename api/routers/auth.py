"""
api/routers/auth.py
=====================
Autenticación propia: registro, login, refresh rotativo, logout y
recuperación de contraseña.

ENDPOINTS:
  POST /api/v1/auth/register                 — crea un usuario nuevo, o avisa a su titular si el email ya existe (respuesta siempre igual)
  POST /api/v1/auth/login                    — devuelve un access token JWT + cookie de refresh
  POST /api/v1/auth/refresh                  — rota el refresh token, devuelve un access token nuevo
  POST /api/v1/auth/logout                   — revoca la sesión (familia de refresh tokens)
  GET  /api/v1/auth/me                       — datos del usuario autenticado (requiere Bearer token)
  POST /api/v1/auth/password-reset/request   — envía un código de 6 dígitos por email
  POST /api/v1/auth/password-reset/confirm   — valida el código y establece la contraseña nueva
  POST /api/v1/auth/verify-email/request     — envía un código de 6 dígitos para verificar el email
  POST /api/v1/auth/verify-email/confirm     — valida el código y marca is_verified=true

VERIFICACIÓN DE EMAIL — SIEMPRE SIN SESIÓN:
  /verify-email/request y /verify-email/confirm no exigen sesión: el cuerpo
  trae `email` (como el reset de contraseña), con captcha en /request y con
  la misma respuesta neutra en todos los casos (ver _VERIFY_REQUEST_RESPONSE),
  igual criterio que password_reset_request/confirm. La cuenta se crea SIN
  verificar en /register; el usuario pide su código desde aquí, no hay vía
  de sesión.

  El código reutiliza PASSWORD_RESET_PEPPER con separación de dominio (ver
  api/auth/security.py:hash_verification_code) — nunca sirve en
  /password-reset/confirm ni viceversa.

  verify_email_confirm revoca TODAS las familias de refresh tokens del
  usuario al verificar con éxito (revoke_all_for_user) — mismo criterio que
  password_reset_confirm: si alguien había iniciado sesión en la cuenta sin
  verificar (p.ej. el atacante de REGISTRO — PRE-SECUESTRO DE CUENTA, más
  abajo), verificar lo echa.

  El acceso a los endpoints de cómputo (/optimize, /retrain) exige email
  verificado (Depends(get_verified_user), ver api/auth/dependencies.py) —
  status, historial y cancelación de jobs ya lanzados NO lo exigen: el
  usuario conserva el control de un job propio pase lo que pase con su
  estado de verificación.

REGISTRO — RESPUESTA NEUTRA Y AVISO DE PRE-SECUESTRO DE CUENTA:
  POST /register comprueba el captcha ANTES que nada más (mismo criterio que
  login, password_reset_request y verify_email_request): un captcha inválido
  responde 400 sin pagar hash_password() ni consultar la BD, para no dejar
  la CPU (un bcrypt por petición) y la cuota de correo del aviso de abajo
  expuestas sin filtro previo. No reabre el oráculo de enumeración: el
  resultado del captcha no depende de si el email existe (se decide antes de
  get_user_by_email), así que el 400 es igual de rápido y de idéntico cuerpo
  para un email nuevo que para uno ya registrado.

  Superado el captcha, POST /register responde siempre 202 con el mismo
  cuerpo fijo (_REGISTER_RESPONSE), exista o no el email — igual criterio
  que password_reset_request. Si el email es nuevo, se crea la cuenta sin
  verificar y sin enviar ningún correo (el usuario pide su código desde
  /verify-email/request). Si el email ya existe, esa cuenta no se toca (ni
  contraseña ni códigos vivos) y se envía un aviso al titular real (ver
  account_exists_notice_email en api/email/templates.py).

  El ataque que este aviso cierra: alguien registra el email de otra
  persona y nunca lo verifica. Si la víctima, más tarde, pide un código
  desde /verify-email/request, recibe uno válido — y al introducirlo
  verificaría la cuenta del atacante con su propio correo. El aviso
  intercepta a la víctima antes de llegar ahí; nunca incluye un código de
  verificación. Va al titular real de la dirección, así que puede decir
  abiertamente que la cuenta existe — la neutralidad se mantiene donde
  importa: en la respuesta HTTP de /register, que es lo único que ve quien
  intenta enumerar cuentas.

  El envío del aviso está sujeto a un freno de una hora por cuenta
  (users.last_register_notice_at, api/auth/db.py::claim_register_notice_slot):
  sin él, repetir el formulario de /register contra el mismo email
  bombardearía el buzón de su titular. Dentro de la hora no se envía nada
  (solo un logger.warning) y la respuesta HTTP no cambia.

  hash_password() se sigue pagando en los dos caminos de /register (email
  nuevo o existente) — es la protección contra el oráculo de temporización
  del commit 2e1e505, y no depende de si se manda el aviso o no.

RECUPERACIÓN DE CONTRASEÑA — CÓDIGO, NO ENLACE:
  El proveedor de correo (Brevo) reescribe toda URL de un email para pasar
  por su propio redirector, lo que dejaría el token de recuperación
  almacenado en un tercero (verificado empíricamente) — por eso se manda un
  código numérico de 6 dígitos en texto plano y el cuerpo del correo no
  contiene ninguna URL (ver api/email/templates.py).

  Un código de 6 dígitos son solo 10^6 combinaciones, forzable por fuerza
  bruta online sin las defensas de api/auth/security.py: contador de
  intentos por código (se invalida a los 5 fallos), un solo código vivo por
  usuario (emitir uno nuevo invalida los anteriores), hash con HMAC-SHA256 y
  pepper de servidor (nunca sha256 pelado) y límite de 3 códigos emitidos
  por usuario y hora. El límite es por email, no por IP: detrás de
  Cloudflare/Caddy request.client.host es la IP del contenedor proxy para
  todas las peticiones, así que un límite por IP penalizaría a todos los
  usuarios como si fueran uno.

  Ambos endpoints devuelven siempre la misma respuesta (202 en /request,
  400 genérico en /confirm ante cualquier fallo) exista o no el email, para
  no convertir el flujo en un oráculo de enumeración de cuentas.

REFRESH EN COOKIE HTTPONLY:
  El access token (JWT) sigue viajando en memoria del cliente vía
  Authorization: Bearer — no se toca aquí. El refresh es un token opaco
  persistido hasheado (ver api/auth/refresh_db.py) que viaja en una cookie
  httpOnly, secure, SameSite=Lax, SIN atributo Domain (host-only: el
  navegador cree que la respuesta viene del origen del frontend, que
  proxya /api/*; un Domain más específico que ese origen sería rechazado en
  silencio) y con Path restringido a /api/v1/auth (no viaja en el resto de
  llamadas a la API).

  Reuso de un token ya rotado (revoked_at no NULL) es señal de robo: no se
  puede saber si quien lo presenta es el usuario legítimo o un atacante que
  copió el token antes de que rotara, así que se revoca la FAMILIA entera
  (toda la sesión), no solo ese token.

is_active — TRES SUPERFICIES, NO SOLO LOGIN:
  Desactivar una cuenta (is_active=false, por SQL directo — no hay endpoint
  de administración) debe cortar el acceso de verdad, y eso son tres sitios:
  /login (evidente), /refresh (el refresh token en cookie vive
  REFRESH_EXPIRE_DAYS días y sin comprobación seguiría emitiendo access
  tokens nuevos) y la sesión ya emitida (un access JWT vale JWT_EXPIRE_MINUTES
  — cubierto por api.auth.dependencies.get_current_user, que ya consulta la
  BD por cada petición y ya comprobaba is_active antes de esta tarea).

  /login comprueba is_active DESPUÉS de verify_password, nunca antes: el
  bcrypt (real o señuelo, ver oráculo de temporización arriba) se paga
  siempre, así que una cuenta desactivada no responde más rápido que una
  activa con contraseña mala — eso volvería a ser un oráculo de
  enumeración. La respuesta ante is_active=false es exactamente la misma
  excepción (mismo objeto _LOGIN_FAILED_ERROR) que una contraseña
  incorrecta: nunca "cuenta desactivada" al cliente, solo al log.

  /refresh no tiene ese problema de temporización (no hay bcrypt: el lookup
  del token es un SHA-256 determinista), así que la comprobación de
  is_active va donde es más barata: después de validar que el token existe,
  no está revocado y no ha expirado, justo antes de rotar. Ante
  is_active=false responde exactamente igual que un token desconocido (401
  "Refresh token inválido." + cookie borrada) y además revoca TODAS las
  familias vivas del usuario (revoke_all_for_user, no solo esta) — mismo
  criterio que password_reset_confirm: is_active=false debe tumbar cada
  sesión abierta, no solo negar este refresh concreto y dejar el resto
  vivo hasta que expire solo.

FRENO DE FUERZA BRUTA EN /login — CONTADOR POR EMAIL, NO POR USER_ID:
  Desde el commit 2e1e505, un intento contra un email inexistente paga el
  mismo bcrypt (vía verify_password_dummy) que uno contra una cuenta real —
  necesario para cerrar el oráculo de temporización, pero también significa
  que un diccionario de emails puede agotar CPU sin acertar ni una
  contraseña. login_attempts (migración 045, ver api/auth/login_attempts_db.py)
  cuenta fallos por email_hash — HMAC-SHA256 de
  api/auth/security.py:hash_login_attempt_email —, NUNCA por user_id: la
  mitad de los ataques son contra emails que no existen, y si el contador
  solo cubriera cuentas reales, el hecho de que se aplicara sería en sí
  mismo un oráculo de enumeración.

  Orden dentro de login(): captcha -> límite (429 si LOGIN_MAX_FAILURES
  fallos en LOGIN_FAILURE_WINDOW_MINUTES, api/auth/security.py) -> bcrypt
  (verify_password / verify_password_dummy, sin tocar su lógica) ->
  registrar el fallo o limpiar el contador. El límite va DESPUÉS del
  captcha (averiguar que un email está bloqueado cuesta resolver un
  captcha) y ANTES del bcrypt (un bloqueo no debe consumir CPU) — un email
  ya bloqueado nunca ejecuta verify_password ni verify_password_dummy, ni
  con la contraseña correcta: si acertar levantara el bloqueo, la fuerza
  bruta seguiría funcionando y el usuario legítimo simplemente espera.

  Se registra un fallo en los tres casos que hoy devuelven el mismo 401
  (_LOGIN_FAILED_ERROR): email inexistente, contraseña incorrecta y cuenta
  desactivada — indistinguibles también en su efecto sobre el contador. NO
  se registra cuando falla el captcha (400): eso ocurre antes de tocar el
  contador, y contarlo permitiría bloquear la cuenta de un tercero sin
  resolver ni un captcha.

  El 429 lleva un Retry-After CALCULADO, no fijo: segundos hasta que el
  fallo más antiguo DENTRO de la ventana salga de ella —
  (más_antiguo + LOGIN_FAILURE_WINDOW_MINUTES) - ahora, redondeado hacia
  arriba, nunca 0 ni negativo (ver _login_locked_error). El cuerpo es una
  constante fija (_LOGIN_LOCKED_MESSAGE), igual para un email real que para
  uno inventado — como el contador va por email exista o no la cuenta, el
  429 no añade ninguna distinción que un atacante no tuviera ya.

  Riesgo aceptado (denegación dirigida contra un tercero) documentado junto
  a LOGIN_MAX_FAILURES / LOGIN_FAILURE_WINDOW_MINUTES en
  api/auth/security.py.
"""

from __future__ import annotations

import logging
import math
from datetime import datetime, timedelta, timezone

from fastapi import APIRouter, BackgroundTasks, Depends, HTTPException, Request, Response, status

from api.auth.captcha import verify_captcha
from api.auth.db import (
    claim_register_notice_slot,
    create_user,
    get_user_by_email,
    get_user_by_id,
    set_verified,
    update_password,
)
from api.auth.dependencies import get_current_user
from api.auth.login_attempts_db import (
    clear_failures,
    count_recent_failures,
    oldest_failure_at,
    record_failure,
)
from api.auth.refresh_db import (
    create_refresh_token,
    get_by_hash,
    revoke_all_for_user,
    revoke_family,
    rotate,
)
from api.auth.reset_db import (
    count_issued_last_hour,
    create_code,
    get_active_by_user,
    increment_attempts,
    invalidate,
    invalidate_all_for_user,
    mark_used,
)
from api.auth.schemas import (
    EmailVerificationConfirm,
    EmailVerificationRequest,
    PasswordResetConfirm,
    PasswordResetRequest,
    TokenResponse,
    UserLogin,
    UserOut,
    UserRegister,
)
from api.auth.security import (
    EMAIL_VERIFICATION_MAX_ATTEMPTS,
    EMAIL_VERIFICATION_MAX_PER_HOUR,
    EMAIL_VERIFICATION_TTL_MINUTES,
    LOGIN_FAILURE_WINDOW_MINUTES,
    LOGIN_MAX_FAILURES,
    PASSWORD_RESET_MAX_ATTEMPTS,
    PASSWORD_RESET_MAX_PER_HOUR,
    PASSWORD_RESET_TTL_MINUTES,
    REFRESH_EXPIRE_DAYS,
    create_access_token,
    hash_login_attempt_email,
    hash_password,
    hash_refresh_token,
    verify_password,
    verify_password_dummy,
    verify_reset_code,
    verify_verification_code,
)
from api.auth.verification_db import _engine as _verification_engine
from api.auth.verification_db import (
    count_issued_last_hour as verification_count_issued_last_hour,
    create_code as create_verification_code,
    get_active_by_user as get_active_verification_by_user,
    increment_attempts as increment_verification_attempts,
    invalidate as invalidate_verification_code,
    mark_used as mark_verification_code_used,
)
from api.email.sender import send_email
from api.email.templates import (
    account_exists_notice_email,
    email_verification_email,
    password_reset_email,
)

logger = logging.getLogger(__name__)

router = APIRouter(tags=["Auth"])

# Mensaje idéntico exista o no el email/código: cada distinción (email no
# registrado vs. inactivo, código caducado vs. equivocado vs. intentos
# agotados) es información que un atacante puede explotar para enumerar
# cuentas o acotar el espacio de búsqueda del código.
_RESET_REQUEST_RESPONSE = {"detail": "Si el email existe, se ha enviado un código."}
_RESET_CONFIRM_ERROR = HTTPException(
    status_code=status.HTTP_400_BAD_REQUEST,
    detail="Código inválido o expirado.",
)

_VERIFY_CONFIRM_ERROR = HTTPException(
    status_code=status.HTTP_400_BAD_REQUEST,
    detail="Código inválido o expirado.",
)
# Una sola constante para exista o no la cuenta, esté o no verificada, o se
# haya superado el límite por hora — mismo criterio que
# _RESET_REQUEST_RESPONSE, mismo status (202) por coherencia con
# password_reset_request.
_VERIFY_REQUEST_RESPONSE = {"detail": "Si el email existe, se ha enviado un código de verificación."}

# Respuesta única de /register, exista o no el email — ver docstring del
# módulo, sección REGISTRO. Cuerpo fijo desde una constante de módulo, igual
# que _RESET_REQUEST_RESPONSE: nunca se construye dinámicamente, para no
# arriesgar una diferencia por accidente entre los dos caminos.
_REGISTER_RESPONSE = {"detail": "Registro recibido. Verifica tu email para activar la cuenta."}

_REFRESH_COOKIE_NAME = "refresh_token"
_REFRESH_COOKIE_PATH = "/api/v1/auth"

# Misma instancia reutilizada en los dos casos de fallo de /login (contraseña
# incorrecta y cuenta desactivada) para que la respuesta sea byte a byte
# idéntica — un mensaje distinto para "cuenta desactivada" sería un oráculo
# de enumeración nuevo (confirmaría que ese email existe). El motivo real va
# al log con logger.warning, nunca al cliente.
_LOGIN_FAILED_ERROR = HTTPException(
    status_code=status.HTTP_401_UNAUTHORIZED,
    detail="Email o contraseña incorrectos.",
)

# Cuerpo fijo del 429 de /login, igual para un email registrado que para uno
# inventado — ver docstring del módulo, FRENO DE FUERZA BRUTA: el contador
# va por email exista o no la cuenta, así que este mensaje no distingue
# nada que un atacante no supiera ya (que ese email concreto ha fallado
# LOGIN_MAX_FAILURES veces).
_LOGIN_LOCKED_MESSAGE = "Demasiados intentos. Inténtalo de nuevo más tarde."


def _login_locked_error(email_hash: str) -> HTTPException:
    """429 con Retry-After CALCULADO: segundos hasta que el fallo más
    antiguo dentro de la ventana (LOGIN_FAILURE_WINDOW_MINUTES) salga de
    ella, es decir (más_antiguo + ventana) - ahora.

    Hueco de carrera: entre el count_recent_failures() que decidió bloquear
    y este oldest_failure_at(), la ventana puede haber expirado del todo
    (p.ej. un login correcto concurrente limpió el contador) — entonces
    oldest_failure_at() devuelve None, remaining_seconds se queda en 0, y
    max(1, ...) evita devolver un Retry-After de 0 o negativo: el cliente
    recibe igualmente un 429 pero con la espera mínima de 1 segundo, nunca
    una cabecera que prometa "ya puedes reintentar" con un número que no
    tiene sentido."""
    oldest = oldest_failure_at(email_hash)
    if oldest is not None:
        if oldest.tzinfo is None:
            oldest = oldest.replace(tzinfo=timezone.utc)
        window_end = oldest + timedelta(minutes=LOGIN_FAILURE_WINDOW_MINUTES)
        remaining_seconds = (window_end - datetime.now(timezone.utc)).total_seconds()
    else:
        remaining_seconds = 0

    retry_after = max(1, math.ceil(remaining_seconds))
    return HTTPException(
        status_code=status.HTTP_429_TOO_MANY_REQUESTS,
        detail=_LOGIN_LOCKED_MESSAGE,
        headers={"Retry-After": str(retry_after)},
    )


def _set_refresh_cookie(response: Response, token: str) -> None:
    """SIN domain (host-only) — ver docstring del módulo."""
    response.set_cookie(
        key=_REFRESH_COOKIE_NAME,
        value=token,
        httponly=True,
        secure=True,
        samesite="lax",
        path=_REFRESH_COOKIE_PATH,
        max_age=REFRESH_EXPIRE_DAYS * 86400,
    )


def _clear_refresh_cookie(response: Response) -> None:
    response.delete_cookie(key=_REFRESH_COOKIE_NAME, path=_REFRESH_COOKIE_PATH)


def _client_ip(request: Request) -> str | None:
    return request.client.host if request.client else None


@router.post(
    "/register",
    status_code=status.HTTP_202_ACCEPTED,
    summary="Registra un usuario nuevo, o avisa al titular si el email ya existe",
    responses={400: {"description": "Captcha inválido."}},
)
def register(payload: UserRegister, background_tasks: BackgroundTasks) -> dict:
    """Respuesta única (_REGISTER_RESPONSE), exista o no el email — ver
    docstring del módulo, sección REGISTRO."""
    # Captcha primero, antes incluso de hash_password(): protege la CPU
    # (un bcrypt por petición) y la cuota de envíos de Brevo del aviso de
    # pre-secuestro de cuenta (ver más abajo) de cualquiera que automatice
    # POST /register. No reabre el oráculo de enumeración: el resultado del
    # captcha no depende de si el email existe (se decide antes de tocar la
    # BD), así que un captcha inválido tarda y responde igual para un email
    # nuevo que para uno ya registrado — mismo criterio que login().
    if not verify_captcha(payload.captcha_token):
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail="Captcha inválido.")

    # hash_password() SIEMPRE se paga antes de mirar si el email existe —
    # si el orden fuera al revés, el camino "email ya existe" saldría antes
    # de pagar el bcrypt y sería ~280ms más rápido que el camino "email
    # nuevo", un oráculo de enumeración de cuentas por temporización (ver
    # docstring del módulo). Si el email ya existe, el hash calculado aquí
    # simplemente se descarta.
    password_hash = hash_password(payload.password)
    user = get_user_by_email(payload.email)

    if user is None:
        # Cuenta nueva, sin verificar, sin correo: el usuario pide su código
        # desde /verify-email/request, que ya tiene su propio captcha.
        create_user(payload.email, password_hash)
        return _REGISTER_RESPONSE

    # El email ya existe: esa cuenta no se toca (ni contraseña ni códigos
    # vivos). Se avisa a su titular real — salvo que ya se le haya avisado
    # hace menos de una hora, para que repetir este formulario no sirva
    # para bombardear su buzón (ver claim_register_notice_slot).
    if claim_register_notice_slot(user["id"]):
        subject, text_body = account_exists_notice_email()
        background_tasks.add_task(send_email, user["email"], subject, text_body)
    else:
        logger.warning(
            "Aviso de registro duplicado omitido (dentro de la última hora) "
            "para user_id=%s", user["id"],
        )

    return _REGISTER_RESPONSE


@router.post(
    "/login",
    response_model=TokenResponse,
    summary="Autentica y devuelve un access token JWT + cookie de refresh",
    responses={
        400: {"description": "Captcha inválido."},
        429: {"description": "Demasiados intentos fallidos para este email. Ver Retry-After."},
    },
)
def login(payload: UserLogin, response: Response, request: Request) -> TokenResponse:
    # Captcha primero: corta el rociado de contraseñas antes de gastar nada
    # de CPU (ver docstring del módulo, FRENO DE FUERZA BRUTA).
    if not verify_captcha(payload.captcha_token):
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail="Captcha inválido.")

    # email_hash identifica el contador exista o no la cuenta -- ver
    # api/auth/login_attempts_db.py. El límite va DESPUÉS del captcha y
    # ANTES del bcrypt: un email ya bloqueado no debe consumir CPU.
    email_hash = hash_login_attempt_email(payload.email)
    if count_recent_failures(email_hash) >= LOGIN_MAX_FAILURES:
        raise _login_locked_error(email_hash)

    user = get_user_by_email(payload.email)

    # Sin cortocircuito: las dos ramas pagan un bcrypt SIEMPRE, para que el
    # tiempo de respuesta no distinga "email no registrado" de "email
    # registrado, contraseña incorrecta" (ver docstring del módulo). Con
    # `user is None or not verify_password(...)`, Python nunca evaluaría
    # verify_password cuando el email no existe — la rama del `or` de la
    # derecha no se ejecuta si la izquierda ya es True — y esa evaluación
    # ahorrada es justamente el oráculo. verify_password_dummy() paga el
    # mismo bcrypt contra un hash señuelo cuyo resultado se descarta.
    if user is None:
        verify_password_dummy(payload.password)
        password_ok = False
    else:
        password_ok = verify_password(payload.password, user["password_hash"])

    if not password_ok:
        record_failure(email_hash)
        raise _LOGIN_FAILED_ERROR

    # is_active DESPUÉS de verify_password, nunca antes: el bcrypt de arriba
    # ya se pagó siempre (rama None incluida, vía verify_password_dummy), así
    # que cortar aquí no reintroduce el oráculo de temporización que cerró el
    # commit 2e1e505 — una cuenta desactivada tarda exactamente lo mismo que
    # una activa con contraseña mala. Mismo objeto de excepción que arriba:
    # el cliente ve un 401 idéntico, nunca "cuenta desactivada".
    if not user["is_active"]:
        logger.warning("Login rechazado: cuenta desactivada (user_id=%s).", user["id"])
        record_failure(email_hash)
        raise _LOGIN_FAILED_ERROR

    # Login correcto: limpia el contador de este email -- un acierto tras
    # varios fallos no debe dejarlo "medio lleno" esperando a expirar solo.
    clear_failures(email_hash)

    token = create_access_token(subject=str(user["id"]))

    # Familia nueva = sesión nueva. user_agent/ip son solo informativos para
    # que el usuario reconozca sus sesiones — NO son control de seguridad.
    refresh_token, _row = create_refresh_token(
        user_id=user["id"],
        user_agent=request.headers.get("user-agent"),
        ip=_client_ip(request),
    )
    _set_refresh_cookie(response, refresh_token)

    return TokenResponse(access_token=token)


@router.post(
    "/refresh",
    response_model=TokenResponse,
    summary="Rota el refresh token (cookie) y devuelve un access token nuevo",
    responses={401: {"description": "Sin cookie, refresh inválido, revocado o expirado."}},
)
def refresh(response: Response, request: Request) -> TokenResponse:
    raw_token = request.cookies.get(_REFRESH_COOKIE_NAME)
    if not raw_token:
        raise HTTPException(status_code=status.HTTP_401_UNAUTHORIZED, detail="No hay sesión.")

    row = get_by_hash(hash_refresh_token(raw_token))
    if row is None:
        _clear_refresh_cookie(response)
        raise HTTPException(status_code=status.HTTP_401_UNAUTHORIZED, detail="Refresh token inválido.")

    if row["revoked_at"] is not None:
        # Reuso de un token ya rotado: no se puede saber si es el usuario
        # legítimo o un atacante que copió el token antes de la rotación.
        # Se revoca la sesión entera (la familia), no solo este token.
        revoke_family(row["family_id"])
        _clear_refresh_cookie(response)
        raise HTTPException(status_code=status.HTTP_401_UNAUTHORIZED, detail="Sesión revocada.")

    expires_at = row["expires_at"]
    if expires_at.tzinfo is None:
        expires_at = expires_at.replace(tzinfo=timezone.utc)
    if expires_at < datetime.now(timezone.utc):
        _clear_refresh_cookie(response)
        raise HTTPException(status_code=status.HTTP_401_UNAUTHORIZED, detail="Refresh token expirado.")

    user = get_user_by_id(row["user_id"])
    if user is None or not user["is_active"]:
        # Cuenta desactivada (o borrada) con un refresh token todavía vivo:
        # mismo 401 y misma limpieza de cookie que un token desconocido (ver
        # rama `row is None` arriba) — replicado a propósito, no es la rama
        # de "sesión revocada" por reuso. Además se revoca CADA familia viva
        # del usuario, no solo esta: is_active=false debe cortar el acceso
        # de verdad en todos los dispositivos, no solo negar este refresh y
        # dejar el resto de tokens vivos hasta que expiren solos en
        # REFRESH_EXPIRE_DAYS días (mismo criterio que
        # password_reset_confirm -> revoke_all_for_user).
        logger.warning(
            "Refresh rechazado: cuenta desactivada (user_id=%s).", row["user_id"]
        )
        revoke_all_for_user(row["user_id"])
        _clear_refresh_cookie(response)
        raise HTTPException(status_code=status.HTTP_401_UNAUTHORIZED, detail="Refresh token inválido.")

    new_refresh_token, _new_row = rotate(
        row,
        user_agent=request.headers.get("user-agent"),
        ip=_client_ip(request),
    )
    _set_refresh_cookie(response, new_refresh_token)

    access_token = create_access_token(subject=str(row["user_id"]))
    return TokenResponse(access_token=access_token)


@router.post(
    "/logout",
    status_code=status.HTTP_204_NO_CONTENT,
    summary="Revoca la sesión (familia de refresh tokens) y borra la cookie",
)
def logout(response: Response, request: Request) -> None:
    raw_token = request.cookies.get(_REFRESH_COOKIE_NAME)
    if raw_token:
        row = get_by_hash(hash_refresh_token(raw_token))
        if row is not None:
            revoke_family(row["family_id"])
    _clear_refresh_cookie(response)


@router.get(
    "/me",
    response_model=UserOut,
    summary="Datos del usuario autenticado",
)
def me(current_user: dict = Depends(get_current_user)) -> UserOut:
    return UserOut.model_validate(current_user)


@router.post(
    "/password-reset/request",
    status_code=status.HTTP_202_ACCEPTED,
    summary="Solicita un código de recuperación de contraseña por email",
    responses={400: {"description": "Captcha inválido."}},
)
def password_reset_request(
    payload: PasswordResetRequest,
    background_tasks: BackgroundTasks,
) -> dict:
    if not verify_captcha(payload.captcha_token):
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail="Captcha inválido.")

    user = get_user_by_email(payload.email)
    if user is None or not user["is_active"]:
        # Ni un email inexistente ni uno inactivo generan código ni correo,
        # pero la respuesta es indistinguible del caso feliz (ver abajo).
        return _RESET_REQUEST_RESPONSE

    if count_issued_last_hour(user["id"]) >= PASSWORD_RESET_MAX_PER_HOUR:
        logger.warning(
            "Límite de códigos de reset por hora alcanzado para user_id=%s", user["id"]
        )
        return _RESET_REQUEST_RESPONSE

    code, _row = create_code(user["id"])
    subject, text_body = password_reset_email(code, PASSWORD_RESET_TTL_MINUTES)

    # BackgroundTasks por dos motivos: no bloquear la respuesta HTTP, y que
    # el tiempo de respuesta no delate si la dirección está registrada — un
    # 202 idéntico pero más lento cuando el usuario existe (por el envío
    # síncrono del email) sería una fuga de enumeración igual de útil para
    # un atacante que un cuerpo de respuesta distinto.
    background_tasks.add_task(send_email, user["email"], subject, text_body)

    return _RESET_REQUEST_RESPONSE


@router.post(
    "/password-reset/confirm",
    status_code=status.HTTP_204_NO_CONTENT,
    summary="Confirma el código recibido por email y establece la contraseña nueva",
    responses={400: {"description": "Código inválido, expirado, ya usado o intentos agotados."}},
)
def password_reset_confirm(payload: PasswordResetConfirm) -> None:
    # Un único 400 genérico para todo fallo: email inexistente/inactivo,
    # sin código vivo, código caducado, código equivocado o intentos
    # agotados son, deliberadamente, indistinguibles desde fuera.
    user = get_user_by_email(payload.email)
    if user is None or not user["is_active"]:
        raise _RESET_CONFIRM_ERROR

    row = get_active_by_user(user["id"])
    if row is None:
        raise _RESET_CONFIRM_ERROR

    expires_at = row["expires_at"]
    if expires_at.tzinfo is None:
        expires_at = expires_at.replace(tzinfo=timezone.utc)
    if expires_at < datetime.now(timezone.utc):
        raise _RESET_CONFIRM_ERROR

    if row["attempts"] >= PASSWORD_RESET_MAX_ATTEMPTS:
        raise _RESET_CONFIRM_ERROR

    if not verify_reset_code(payload.code, row["code_hash"]):
        attempts = increment_attempts(row["id"])
        if attempts >= PASSWORD_RESET_MAX_ATTEMPTS:
            invalidate(row["id"])
        raise _RESET_CONFIRM_ERROR

    mark_used(row["id"])
    update_password(user["id"], hash_password(payload.new_password))
    invalidate_all_for_user(user["id"])

    # Deliberado: si alguien recupera la contraseña es porque perdió el
    # acceso o sospecha que se la comprometieron, así que toda sesión
    # abierta debe morir. Limitación conocida y aceptada: los access JWT ya
    # emitidos siguen siendo válidos hasta JWT_EXPIRE_MINUTES — el JWT es
    # stateless y esta revocación solo alcanza a los refresh tokens.
    revoke_all_for_user(user["id"])


@router.post(
    "/verify-email/request",
    status_code=status.HTTP_202_ACCEPTED,
    summary="Solicita un código de verificación de email",
    responses={400: {"description": "Captcha inválido."}},
)
def verify_email_request(
    payload: EmailVerificationRequest,
    background_tasks: BackgroundTasks,
) -> dict:
    if not verify_captcha(payload.captcha_token):
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail="Captcha inválido.")

    user = get_user_by_email(payload.email)
    if user is None or not user["is_active"] or user["is_verified"]:
        # Ni una cuenta inexistente/inactiva ni una ya verificada generan
        # código ni correo, pero la respuesta es indistinguible del caso
        # feliz (ver _VERIFY_REQUEST_RESPONSE).
        return _VERIFY_REQUEST_RESPONSE

    if verification_count_issued_last_hour(user["id"]) >= EMAIL_VERIFICATION_MAX_PER_HOUR:
        # NO se puede responder 429: solo una cuenta que existe puede
        # superar el límite, así que un 429 sería un oráculo de enumeración
        # perfecto.
        logger.warning(
            "Límite de códigos de verificación por hora alcanzado para user_id=%s", user["id"]
        )
        return _VERIFY_REQUEST_RESPONSE

    code, _row = create_verification_code(user["id"])
    subject, text_body = email_verification_email(code, EMAIL_VERIFICATION_TTL_MINUTES)

    # BackgroundTasks por el mismo motivo que password_reset_request: un 202
    # más lento cuando el usuario existe delataría tanto como un cuerpo
    # distinto.
    background_tasks.add_task(send_email, user["email"], subject, text_body)

    return _VERIFY_REQUEST_RESPONSE


@router.post(
    "/verify-email/confirm",
    status_code=status.HTTP_204_NO_CONTENT,
    summary="Confirma el código de verificación y marca el email como verificado",
    responses={400: {"description": "Código inválido, expirado, ya usado o intentos agotados."}},
)
def verify_email_confirm(payload: EmailVerificationConfirm) -> None:
    # Localiza el usuario por email, no por sesión. Mismo 400 genérico que
    # un código equivocado — un email inexistente aquí no debe ser
    # distinguible desde fuera (mismo criterio que password_reset_confirm).
    user = get_user_by_email(payload.email)
    if user is None or not user["is_active"]:
        raise _VERIFY_CONFIRM_ERROR
    uid = user["id"]

    # Un único 400 genérico para todo fallo: sin código vivo, código
    # caducado, código equivocado o intentos agotados son, deliberadamente,
    # indistinguibles desde fuera (mismo criterio que /password-reset/confirm).
    row = get_active_verification_by_user(uid)
    if row is None:
        raise _VERIFY_CONFIRM_ERROR

    expires_at = row["expires_at"]
    if expires_at.tzinfo is None:
        expires_at = expires_at.replace(tzinfo=timezone.utc)
    if expires_at < datetime.now(timezone.utc):
        raise _VERIFY_CONFIRM_ERROR

    if row["attempts"] >= EMAIL_VERIFICATION_MAX_ATTEMPTS:
        raise _VERIFY_CONFIRM_ERROR

    if not verify_verification_code(payload.code, row["code_hash"]):
        attempts = increment_verification_attempts(row["id"])
        if attempts >= EMAIL_VERIFICATION_MAX_ATTEMPTS:
            invalidate_verification_code(row["id"])
        raise _VERIFY_CONFIRM_ERROR

    # mark_used() y el UPDATE de users.is_verified ocurren en la MISMA
    # transacción: si el proceso muriera entre medias, un código no debe
    # poder quedar "usado" sin que la cuenta llegara a verificarse.
    with _verification_engine.begin() as conn:
        mark_verification_code_used(row["id"], conn=conn)
        set_verified(uid, conn=conn)

    # Si un atacante había iniciado sesión en esta cuenta sin verificar
    # (p.ej. tras registrar el email de otra persona sin verificarlo — ver
    # docstring del módulo, REGISTRO), verificar la echa: mismo criterio que
    # password_reset_confirm, toda sesión abierta debe morir.
    revoke_all_for_user(uid)
