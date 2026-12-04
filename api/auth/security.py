"""
api/auth/security.py
=====================
Primitivas de seguridad para la autenticación propia (JWT + bcrypt + refresh
token opaco).

VARIABLES DE ENTORNO:
  JWT_SECRET_KEY      Clave secreta HS256. Obligatoria — sin default hardcodeado.
                       Generar con: python -c "import secrets; print(secrets.token_urlsafe(48))"
  JWT_EXPIRE_MINUTES  Minutos de validez del access token. Default: 15.
  REFRESH_EXPIRE_DAYS Días de validez del refresh token (cookie httpOnly). Default: 7.

REFRESH TOKEN — SHA-256, NO bcrypt:
  hash_password() de aquí abajo usa bcrypt porque protege una password de
  baja entropía elegida por un humano, donde el coste computacional del
  hash es la defensa contra fuerza bruta. El refresh token es justo lo
  contrario: 32+ bytes aleatorios generados por secrets.token_urlsafe(), ya
  con entropía criptográfica — no hay nada que "forzar" por fuerza bruta,
  así que el coste extra de bcrypt no aporta seguridad, solo latencia.
  Además, y esto es lo que de verdad importa: bcrypt genera un SALT
  ALEATORIO en cada llamada, por lo que hash_password(t) != hash_password(t)
  entre invocaciones. El refresh se busca en BD con
  "WHERE token_hash = :h" (igualdad exacta) — con bcrypt esa query nunca
  encontraría la fila, porque el hash que se generó al guardar el token no
  coincide con el que se genera al verificarlo. sha256 es determinista
  (mismo input → mismo output siempre), que es exactamente lo que un
  lookup por igualdad necesita. NO cambiar esto a bcrypt.

CÓDIGO DE RESET DE CONTRASEÑA — HMAC-SHA256 con pepper, NO sha256 pelado:
  El refresh token de arriba tiene 32 bytes generados por secrets.token_urlsafe()
  — 256 bits de entropía. Un sha256 pelado es seguro ahí porque no hay forma
  de enumerar el espacio de entrada. El código de reset es justo lo
  contrario: 6 dígitos, solo 10^6 combinaciones (~20 bits). Con sha256 pelado,
  cualquiera que lea (o robe) la tabla password_reset_codes puede generar el
  millón de hashes posibles fuera de la base de datos y encontrar el código
  en claro al instante — el hash no protege nada. Con HMAC-SHA256 y un pepper
  que vive solo en el servidor (PASSWORD_RESET_PEPPER, nunca en la BD ni en
  el repo), ese ataque offline deja de ser viable: hace falta el pepper para
  generar la tabla de hashes. La defensa real contra fuerza bruta ONLINE es
  otra (PASSWORD_RESET_MAX_ATTEMPTS, un código vivo por usuario) — el pepper
  cubre el escenario de "se filtró la base de datos".
  hash_reset_code() es determinista a propósito (mismo código + mismo pepper
  → mismo hash siempre), igual que hash_refresh_token(), para poder buscar
  por igualdad en BD.
"""

from __future__ import annotations

import hashlib
import hmac
import os
import secrets
from datetime import datetime, timedelta, timezone

import jwt
from passlib.context import CryptContext

_pwd_context = CryptContext(schemes=["bcrypt"], deprecated="auto")

JWT_ALGORITHM = "HS256"

JWT_SECRET_KEY = os.getenv("JWT_SECRET_KEY")
if not JWT_SECRET_KEY:
    raise RuntimeError(
        "JWT_SECRET_KEY no está definida. Genera una con: "
        'python -c "import secrets; print(secrets.token_urlsafe(48))" '
        "y añádela a tu .env."
    )

JWT_EXPIRE_MINUTES = int(os.getenv("JWT_EXPIRE_MINUTES", "15"))
REFRESH_EXPIRE_DAYS = int(os.getenv("REFRESH_EXPIRE_DAYS", "7"))

# PASSWORD_RESET_PEPPER: mismo patrón fail-closed que JWT_SECRET_KEY de arriba
# — sin él, el hash del código de reset sería sha256 pelado y un volcado de
# la BD permitiría recuperar cualquier código en claro (ver docstring del
# módulo). NO reutilizar JWT_SECRET_KEY: son secretos con propósitos
# distintos, y rotar uno no debe invalidar el otro.
PASSWORD_RESET_PEPPER = os.getenv("PASSWORD_RESET_PEPPER")
if not PASSWORD_RESET_PEPPER:
    raise RuntimeError(
        "PASSWORD_RESET_PEPPER no está definida. Genera una con: "
        'python -c "import secrets; print(secrets.token_urlsafe(48))" '
        "y añádela a tu .env."
    )

PASSWORD_RESET_TTL_MINUTES = int(os.getenv("PASSWORD_RESET_TTL_MINUTES", "10"))
PASSWORD_RESET_MAX_ATTEMPTS = 5
PASSWORD_RESET_MAX_PER_HOUR = 3

# Verificación de email — mismo mecanismo que el reset de arriba (código de 6
# dígitos, HMAC-SHA256 con PASSWORD_RESET_PEPPER), TTL más largo porque aquí
# no hay presión de "perdiste el acceso a la cuenta": el usuario acaba de
# registrarse y puede tardar en abrir el correo.
EMAIL_VERIFICATION_TTL_MINUTES = int(os.getenv("EMAIL_VERIFICATION_TTL_MINUTES", "30"))
EMAIL_VERIFICATION_MAX_ATTEMPTS = 5
EMAIL_VERIFICATION_MAX_PER_HOUR = 3

# Freno de fuerza bruta en /login (ver api/auth/login_attempts_db.py y
# api/routers/auth.py) -- LOGIN_MAX_FAILURES fallos en LOGIN_FAILURE_WINDOW_MINUTES
# minutos bloquean un email con 429.
#
# RIESGO ACEPTADO: este freno es también una vía de denegación DIRIGIDA —
# quien conozca un email puede fallar LOGIN_MAX_FAILURES veces a propósito y
# dejar a su titular fuera LOGIN_FAILURE_WINDOW_MINUTES minutos, sin
# necesitar su contraseña. Lo que lo hace asumible es el orden de
# comprobaciones dentro de login(): el captcha va SIEMPRE antes que este
# contador, así que esos 10 fallos exigen resolver 10 captchas, no son
# gratis para quien ataca; y la ventana es corta a propósito — un bloqueo de
# horas convertiría la defensa en un arma de denegación mejor que la fuerza
# bruta que evita. Si se tocan estos números, hay que volver a pesar ese
# equilibrio (captcha delante + ventana corta), no solo subir el límite
# pensando en "más seguridad".
LOGIN_MAX_FAILURES = 10
LOGIN_FAILURE_WINDOW_MINUTES = 30


def hash_password(password: str) -> str:
    return _pwd_context.hash(password)


def verify_password(plain_password: str, password_hash: str) -> bool:
    return _pwd_context.verify(plain_password, password_hash)


# Hash señuelo para /login: cuando el email no existe, verify_password_dummy()
# de abajo paga el mismo bcrypt que un intento contra un usuario real pagaría
# en verify_password(), para que el tiempo de respuesta no distinga "email no
# registrado" de "email registrado, contraseña incorrecta" (oráculo de
# enumeración de cuentas por temporización). Generado sobre una contraseña
# aleatoria en el momento del import — no un literal en el repo — así que
# nadie conoce ni puede conocer la preimagen. Coste: un bcrypt, una vez, al
# arrancar el proceso.
_DUMMY_PASSWORD_HASH = hash_password(secrets.token_urlsafe(32))


def verify_password_dummy(plain_password: str) -> bool:
    """Verifica `plain_password` contra el hash señuelo y descarta el
    resultado — solo existe por su coste en CPU (un bcrypt), nunca por su
    valor de retorno. Ver docstring de _DUMMY_PASSWORD_HASH."""
    return _pwd_context.verify(plain_password, _DUMMY_PASSWORD_HASH)


def create_access_token(subject: str) -> str:
    """Crea un JWT firmado con HS256. `subject` es el user id como string."""
    now = datetime.now(timezone.utc)
    payload = {
        "sub": subject,
        "iat": now,
        "exp": now + timedelta(minutes=JWT_EXPIRE_MINUTES),
    }
    return jwt.encode(payload, JWT_SECRET_KEY, algorithm=JWT_ALGORITHM)


def decode_access_token(token: str) -> dict:
    """Decodifica y valida un JWT. Lanza jwt.PyJWTError si es inválido/expirado."""
    return jwt.decode(token, JWT_SECRET_KEY, algorithms=[JWT_ALGORITHM])


def generate_refresh_token() -> str:
    """Genera un refresh token opaco (NO es un JWT): 32 bytes aleatorios
    codificados en base64 URL-safe. Es el único momento en que existe en
    claro — se persiste solo su hash (ver hash_refresh_token)."""
    return secrets.token_urlsafe(32)


def hash_refresh_token(token: str) -> str:
    """SHA-256 determinista para lookup por igualdad en BD. Ver el docstring
    del módulo: NUNCA usar bcrypt aquí (salt aleatorio → el lookup
    "WHERE token_hash = :h" no encontraría nada)."""
    return hashlib.sha256(token.encode()).hexdigest()


def generate_reset_code() -> str:
    """Código de 6 dígitos con relleno de ceros a la izquierda, uniforme en
    [000000, 999999]. secrets.randbelow(), NUNCA random — este código protege
    el acceso a la cuenta y necesita un generador criptográficamente seguro."""
    return f"{secrets.randbelow(1_000_000):06d}"


def hash_reset_code(code: str) -> str:
    """HMAC-SHA256 con PASSWORD_RESET_PEPPER. Ver el docstring del módulo
    para por qué aquí hace falta pepper y en hash_refresh_token() no."""
    return hmac.new(
        PASSWORD_RESET_PEPPER.encode(), code.encode(), hashlib.sha256
    ).hexdigest()


def verify_reset_code(code: str, code_hash: str) -> bool:
    """Compara en tiempo constante — nunca `==`, que corta en el primer
    carácter distinto y filtra por temporización cuánto del hash acertó."""
    return hmac.compare_digest(hash_reset_code(code), code_hash)


def generate_verification_code() -> str:
    """Código de 6 dígitos para verificación de email. Ver generate_reset_code
    — mismo generador, mismo motivo (secrets.randbelow, nunca random)."""
    return f"{secrets.randbelow(1_000_000):06d}"


def hash_verification_code(code: str) -> str:
    """HMAC-SHA256 con PASSWORD_RESET_PEPPER (reutilizado, ver prompt de la
    tarea: ninguna variable de entorno nueva) pero con separación de dominio
    — el mensaje es "email_verification:{code}", no el código pelado. Sin
    ese prefijo, un código de verificación y un código de reset del mismo
    usuario que coincidieran en dígitos (10^6 posibilidades, colisión nada
    rara) producirían el mismo HMAC, y verify_verification_code aceptaría
    por error un código emitido para el otro flujo (y viceversa en
    verify_reset_code). El prefijo hace que ambos hashes vivan en espacios
    disjuntos aunque compartan pepper y código en claro."""
    return hmac.new(
        PASSWORD_RESET_PEPPER.encode(), f"email_verification:{code}".encode(), hashlib.sha256
    ).hexdigest()


def verify_verification_code(code: str, code_hash: str) -> bool:
    """Compara en tiempo constante — nunca `==`, mismo motivo que
    verify_reset_code."""
    return hmac.compare_digest(hash_verification_code(code), code_hash)


def hash_login_attempt_email(email: str) -> str:
    """HMAC-SHA256 con PASSWORD_RESET_PEPPER (reutilizado, sin variable de
    entorno nueva) y separación de dominio — el mensaje es
    "login_attempt:{email}", nunca el email pelado. Ver el docstring de
    hash_verification_code para por qué importa el prefijo: sin él, un hash
    de intento de login que coincidiera por casualidad con un hash de otro
    flujo que también usara HMAC-SHA256+pepper sobre el mismo texto sería
    indistinguible entre dominios.
    Normaliza a minúsculas antes de hashear: users.email es citext
    (A@B.com y a@b.com son el mismo usuario para Postgres), así que sin
    normalizar el mismo email generaría dos contadores distintos según la
    capitalización con la que se escriba, y el límite se saltaría
    trivialmente cambiando una mayúscula. Determinista a propósito, igual
    que hash_reset_code() y hash_verification_code() — login_attempts_db.py
    busca por igualdad de email_hash."""
    normalized_email = email.lower()
    return hmac.new(
        PASSWORD_RESET_PEPPER.encode(),
        f"login_attempt:{normalized_email}".encode(),
        hashlib.sha256,
    ).hexdigest()
