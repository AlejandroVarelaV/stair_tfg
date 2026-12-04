"""
api/auth/captcha.py
=====================
Verificación de captcha, usada por api/routers/auth.py en:
  POST /register
  POST /login
  POST /password-reset/request
  POST /verify-email/request

Sin esto, cada uno de esos endpoints es un oráculo gratuito para lanzar
bcrypt, códigos de reset/verificación (y por tanto emails) o avisos de
pre-secuestro de cuenta contra cualquier dirección, o para automatizar el
conteo de emails registrados vía timing si no hubiera además una respuesta
uniforme (202/400 fijo) en cada uno de ellos.

CAPTCHA_PROVIDER:
  none       (default) — verify_captcha() devuelve True sin comprobar nada.
             Es lo que permite que la suite de tests y el desarrollo local
             corran sin clave de Turnstile.
  turnstile  — verifica el token contra el endpoint de siteverify de
               Cloudflare Turnstile.

Fail-closed: CAPTCHA_PROVIDER=turnstile sin TURNSTILE_SECRET_KEY es
RuntimeError al importar el módulo, igual que JWT_SECRET_KEY.

NO se manda la IP del cliente a siteverify (parámetro `remoteip`, opcional
en la API de Turnstile): el backend está detrás de Cloudflare/Caddy y
request.client.host es la IP del contenedor proxy para todas las
peticiones, no la del visitante real — mandarla no aportaría nada y podría
hacer que Turnstile penalizara todas las peticiones como si vinieran de una
sola IP.
"""

from __future__ import annotations

import logging
import os

import requests

logger = logging.getLogger(__name__)

CAPTCHA_PROVIDER = os.getenv("CAPTCHA_PROVIDER", "none").lower()
TURNSTILE_SECRET_KEY = os.getenv("TURNSTILE_SECRET_KEY")

if CAPTCHA_PROVIDER == "turnstile" and not TURNSTILE_SECRET_KEY:
    raise RuntimeError(
        "CAPTCHA_PROVIDER=turnstile pero TURNSTILE_SECRET_KEY no está "
        "definida. Configúrala en tu .env o cambia CAPTCHA_PROVIDER a "
        "'none' para desarrollo local."
    )

_TURNSTILE_VERIFY_URL = "https://challenges.cloudflare.com/turnstile/v0/siteverify"
_TURNSTILE_TIMEOUT_SECONDS = 10


def verify_captcha(token: str | None) -> bool:
    if CAPTCHA_PROVIDER == "none":
        return True

    if not token:
        return False

    try:
        resp = requests.post(
            _TURNSTILE_VERIFY_URL,
            data={"secret": TURNSTILE_SECRET_KEY, "response": token},
            timeout=_TURNSTILE_TIMEOUT_SECONDS,
        )
        resp.raise_for_status()
        return bool(resp.json().get("success"))
    except requests.RequestException:
        logger.error("Fallo verificando captcha con Turnstile", exc_info=True)
        return False
