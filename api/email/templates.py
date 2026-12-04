"""
api/email/templates.py
========================
Texto de los emails de códigos de recuperación de contraseña y de
verificación de email.

El proveedor de correo transaccional (Brevo) reescribe toda URL de un email
para pasar por su propio redirector — un enlace quedaría almacenado en un
tercero. Por eso ambos flujos usan un código numérico y este texto NO debe
contener ninguna URL, ni siquiera en texto plano.
"""

from __future__ import annotations


def password_reset_email(code: str, ttl_minutes: int) -> tuple[str, str]:
    """Devuelve (subject, text) para el email del código de reset."""
    subject = "Tu código para restablecer la contraseña"
    text = (
        f"Tu código para restablecer la contraseña es: {code}\n\n"
        f"Este código caduca en {ttl_minutes} minutos y solo puede usarse una vez.\n\n"
        "Si no has pedido este cambio, puedes ignorar este mensaje: tu "
        "contraseña seguirá siendo la misma."
    )
    return subject, text


def email_verification_email(code: str, ttl_minutes: int) -> tuple[str, str]:
    """Devuelve (subject, text) para el email del código de verificación
    de cuenta. Mismo motivo que password_reset_email: sin URLs."""
    subject = "Tu código para verificar tu email"
    text = (
        f"Tu código para verificar tu email es: {code}\n\n"
        f"Este código caduca en {ttl_minutes} minutos y solo puede usarse una vez.\n\n"
        "Si no has creado ninguna cuenta, puedes ignorar este mensaje."
    )
    return subject, text


def account_exists_notice_email() -> tuple[str, str]:
    """Devuelve (subject, text) para el aviso que se manda al titular real de
    un email cuando alguien intenta registrarlo de nuevo (ver
    api/routers/auth.py::register). Nunca incluye un código de verificación
    ni un enlace: si lo incluyera, cualquiera que registrara la dirección de
    otra persona podría usar este mismo aviso para verificar la cuenta con
    el correo de la víctima."""
    subject = "Ya tienes una cuenta en STAIR"
    text = (
        "Alguien ha intentado registrar esta dirección de email en STAIR, "
        "pero ya tiene una cuenta asociada.\n\n"
        "Si has sido tú, puedes iniciar sesión con normalidad.\n\n"
        "Si no recuerdas tu contraseña, puedes recuperarla desde la pantalla "
        "de inicio de sesión.\n\n"
        "Si no has sido tú, puedes ignorar este mensaje: tu cuenta no ha "
        "sufrido ningún cambio."
    )
    return subject, text
