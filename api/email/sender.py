"""
api/email/sender.py
=====================
Envío de emails transaccionales. Backend seleccionable con EMAIL_BACKEND:

  console (default) — escribe el email en el log vía logging, no sale a la
                       red. Permite que la suite de tests y el desarrollo
                       local corran sin clave de Brevo ni conexión: el
                       código de reset se lee directamente del log.
  brevo              — POST a la API transaccional de Brevo
                       (https://api.brevo.com/v3/smtp/email).

Fail-closed: si EMAIL_BACKEND=brevo y falta BREVO_API_KEY o
EMAIL_SENDER_ADDRESS, RuntimeError al importar el módulo — nunca se degrada
a console en silencio, porque eso dejaría al usuario sin poder recuperar su
cuenta sin ningún aviso en los logs de arranque.

CONTACTO BLOQUEADO: Brevo añade a los emails transaccionales una cabecera
List-Unsubscribe de una pulsación que el cliente de correo del destinatario
puede activar sin que el usuario lo pida explícitamente. Si eso ocurre,
Brevo rechaza envíos futuros a esa dirección con un error de "contacto en
lista de bloqueados" — y ese email de reset es precisamente el único canal
que le queda a un usuario que perdió el acceso a su cuenta. Por eso, ante
ese error específico, send_email desbloquea el contacto y reintenta una
sola vez antes de rendirse — nunca lanza excepción hacia el endpoint, para
que un fallo de envío no tumbe la respuesta HTTP (que además debe ser
idéntica exista o no el email, ver api/routers/auth.py).
"""

from __future__ import annotations

import logging
import os
from urllib.parse import quote

import requests

logger = logging.getLogger(__name__)

EMAIL_BACKEND = os.getenv("EMAIL_BACKEND", "console").lower()

BREVO_API_KEY = os.getenv("BREVO_API_KEY")
EMAIL_SENDER_ADDRESS = os.getenv("EMAIL_SENDER_ADDRESS")
EMAIL_SENDER_NAME = os.getenv("EMAIL_SENDER_NAME", "STAIR")
EMAIL_REPLY_TO = os.getenv("EMAIL_REPLY_TO")

if EMAIL_BACKEND == "brevo" and not BREVO_API_KEY:
    raise RuntimeError(
        "EMAIL_BACKEND=brevo pero BREVO_API_KEY no está definida. Configúrala "
        "en tu .env o cambia EMAIL_BACKEND a 'console' para desarrollo local."
    )
if EMAIL_BACKEND == "brevo" and not EMAIL_SENDER_ADDRESS:
    raise RuntimeError(
        "EMAIL_BACKEND=brevo pero EMAIL_SENDER_ADDRESS no está definida. "
        "Configúrala en tu .env."
    )

_BREVO_SEND_URL = "https://api.brevo.com/v3/smtp/email"
_BREVO_CONTACTS_URL = "https://api.brevo.com/v3/contacts"
_BREVO_TIMEOUT_SECONDS = 10


def send_email(to: str, subject: str, text: str) -> None:
    if EMAIL_BACKEND == "brevo":
        _send_via_brevo(to, subject, text)
    else:
        _send_via_console(to, subject, text)


def _send_via_console(to: str, subject: str, text: str) -> None:
    logger.info("EMAIL [console backend] to=%s subject=%r\n%s", to, subject, text)


def _send_via_brevo(to: str, subject: str, text: str, *, _retried: bool = False) -> None:
    headers = {"api-key": BREVO_API_KEY, "content-type": "application/json"}
    payload = {
        "sender": {"name": EMAIL_SENDER_NAME, "email": EMAIL_SENDER_ADDRESS},
        "to": [{"email": to}],
        "subject": subject,
        # Solo textContent, nunca htmlContent — ver prompt de la tarea: un
        # cuerpo HTML es más superficie para que el redirector/preview de
        # Brevo reescriba enlaces, y aquí no debe haber ninguno.
        "textContent": text,
    }
    if EMAIL_REPLY_TO:
        payload["replyTo"] = {"email": EMAIL_REPLY_TO}

    try:
        resp = requests.post(
            _BREVO_SEND_URL, json=payload, headers=headers, timeout=_BREVO_TIMEOUT_SECONDS
        )
    except requests.RequestException:
        logger.error("Fallo de red enviando email vía Brevo a %s", to, exc_info=True)
        return

    if resp.ok:
        message_id = resp.json().get("messageId")
        logger.info("Email enviado vía Brevo a %s (messageId=%s)", to, message_id)
        return

    if _is_contact_blocked(resp) and not _retried:
        logger.warning(
            "BREVO_CONTACT_BLOCKED: %s está en la lista de bloqueados de Brevo, "
            "desbloqueando y reintentando",
            to,
        )
        if _unblock_contact(to):
            _send_via_brevo(to, subject, text, _retried=True)
            return

    logger.error(
        "Fallo enviando email vía Brevo a %s: status=%s body=%s",
        to, resp.status_code, resp.text,
    )


def _is_contact_blocked(resp: "requests.Response") -> bool:
    try:
        body = resp.json()
    except ValueError:
        return False
    message = str(body.get("message", "")).lower()
    return "blacklist" in message or "blocked" in message


def _unblock_contact(email: str) -> bool:
    headers = {"api-key": BREVO_API_KEY, "content-type": "application/json"}
    try:
        resp = requests.put(
            f"{_BREVO_CONTACTS_URL}/{quote(email, safe='')}",
            json={"emailBlacklisted": False},
            headers=headers,
            timeout=_BREVO_TIMEOUT_SECONDS,
        )
    except requests.RequestException:
        logger.error("Fallo de red desbloqueando contacto %s en Brevo", email, exc_info=True)
        return False

    if not resp.ok:
        logger.error(
            "Fallo desbloqueando contacto %s en Brevo: status=%s body=%s",
            email, resp.status_code, resp.text,
        )
        return False
    return True
