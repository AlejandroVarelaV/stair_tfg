"""
data_pipeline/tests/conftest.py
=================================
Configuración compartida de la suite de tests.

RESPONSABILIDADES:

1) Autosuficiencia frente a variables de entorno (P2). api.auth.security
   exige JWT_SECRET_KEY sin default — si no está definida, IMPORTAR
   api.main revienta con RuntimeError. Se fija un valor dummy aquí, en el
   conftest raíz de la suite, que pytest carga ANTES de recolectar/importar
   cualquier módulo de test. Usa os.environ.setdefault: si el entorno real
   ya trae un valor (p.ej. shell con .env sourceado a mano), ese valor gana
   y esta línea no hace nada. Nunca se lee ni se hardcodea el secreto real
   de .env — es un valor dummy solo para que arranque la firma/verificación
   de JWT en tests, donde nunca se valida un JWT emitido en producción.
   Mismo mecanismo, mismo motivo, para PASSWORD_RESET_PEPPER (api.auth.security
   también exige esta fail-closed sin default — ver el flujo de reset de
   contraseña).
   JWT_SECRET_KEY y PASSWORD_RESET_PEPPER son las únicas variables sin default
   en el árbol de imports de api.main (verificado con grep sobre api/ — el
   resto de os.getenv() ya tienen fallback, p.ej. DATABASE_URL).

   Mismo motivo para DATABASE_URL: api.jobs.queue construye su engine a
   nivel de módulo con os.getenv("DATABASE_URL", "postgresql://user:pass@
   localhost:5432/sp500") — un default que no apunta a ningún Postgres real
   en local. Como ese engine se crea en el momento del import (aunque la
   conexión sea perezosa), fijar aquí el default correcto para desarrollo
   local ("postgresql:///market_data", peer auth vía socket Unix) garantiza
   que cualquier test que importe api.jobs.queue — directa o
   transitivamente, sin importar el orden de colección — vea el mismo
   Postgres local que usan las fixtures de otros tests de integración
   (p.ej. test_shap.py::db_txn). setdefault: si el entorno real ya trae
   DATABASE_URL (CI, droplet), ese valor gana.

2) Override de get_current_user con setup/teardown (P1). Antes, el override
   se registraba a nivel de módulo en un fichero de test y nunca se
   revertía — como pytest importa todos los módulos de test durante la
   colección, ese override quedaba activo sobre el objeto `app` compartido
   durante el resto de la sesión, filtrándose a otros ficheros según el
   orden de colección. La fixture `auth_override` de abajo hace el
   set/pop en cada test individual, así que nunca sobrevive más allá del
   test que la pide. Los tests que verifican 401 simplemente no la piden.
"""

from __future__ import annotations

import os

# Debe ejecutarse ANTES de que cualquier módulo de test importe api.main.
os.environ.setdefault("JWT_SECRET_KEY", "test-only-dummy-secret-not-for-production")
os.environ.setdefault("PASSWORD_RESET_PEPPER", "test-only-dummy-pepper-not-for-production")

# Debe ejecutarse ANTES de que cualquier módulo de test importe api.jobs.queue
# (directa o transitivamente, p.ej. vía scripts.run_job_worker).
os.environ.setdefault("DATABASE_URL", "postgresql:///market_data")

import pytest

FAKE_USER = {
    "id": 1,
    "email": "test@example.com",
    "password_hash": "x",
    "is_active": True,
    "is_verified": True,
    "created_at": None,
}


@pytest.fixture
def auth_override():
    """
    Sobreescribe get_current_user con un usuario fake (id=1) mientras el
    test que la pide está en ejecución. Teardown garantizado (try/finally),
    incluso si el test falla o lanza — el override nunca sobrevive al test.

    Uso:
        def test_algo(auth_override):
            resp = client.post(...)  # autenticado como FAKE_USER
            assert auth_override["id"] == 1
    """
    from api.main import app
    from api.auth.dependencies import get_current_user

    app.dependency_overrides[get_current_user] = lambda: FAKE_USER
    try:
        yield FAKE_USER
    finally:
        app.dependency_overrides.pop(get_current_user, None)
