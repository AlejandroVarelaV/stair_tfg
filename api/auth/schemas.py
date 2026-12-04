"""
api/auth/schemas.py
====================
Modelos Pydantic para el flujo de registro/login/sesión.
"""

from __future__ import annotations

from datetime import datetime

from pydantic import BaseModel, EmailStr, Field


class UserRegister(BaseModel):
    """Payload para POST /api/v1/auth/register."""
    email:         EmailStr
    password:      str = Field(min_length=8, max_length=72)
    captcha_token: str | None = None


class UserLogin(BaseModel):
    """Payload para POST /api/v1/auth/login."""
    email:         EmailStr
    password:      str
    captcha_token: str | None = None


class UserOut(BaseModel):
    """Representación pública de un usuario (nunca incluye password_hash)."""
    id:         int
    email:      EmailStr
    is_verified: bool
    created_at: datetime

    model_config = {"from_attributes": True}


class TokenResponse(BaseModel):
    """Respuesta de POST /api/v1/auth/login."""
    access_token: str
    token_type:   str = "bearer"


class PasswordResetRequest(BaseModel):
    """Payload para POST /api/v1/auth/password-reset/request."""
    email:         EmailStr
    captcha_token: str | None = None


class PasswordResetConfirm(BaseModel):
    """Payload para POST /api/v1/auth/password-reset/confirm."""
    email:        EmailStr
    code:         str = Field(pattern=r"^\d{6}$")
    new_password: str = Field(min_length=8, max_length=72)


class EmailVerificationRequest(BaseModel):
    """Payload para POST /api/v1/auth/verify-email/request. Sin sesión —
    ver api/routers/auth.py."""
    email:         EmailStr
    captcha_token: str | None = None


class EmailVerificationConfirm(BaseModel):
    """Payload para POST /api/v1/auth/verify-email/confirm. Sin sesión —
    busca el usuario por email, ver api/routers/auth.py."""
    email: EmailStr
    code:  str = Field(pattern=r"^\d{6}$")
