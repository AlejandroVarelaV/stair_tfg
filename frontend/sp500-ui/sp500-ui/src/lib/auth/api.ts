import { apiGet, apiPost, ApiError } from "@/lib/api/client";
import { useAuthStore, type AuthUser } from "@/lib/auth/store";

export interface UserOut {
  id: number;
  email: string;
  is_verified: boolean;
  created_at: string;
}

interface TokenResponse {
  access_token: string;
  token_type: string;
}

function toAuthUser(u: UserOut): AuthUser {
  return { email: u.email, is_verified: u.is_verified };
}

/**
 * Crea un usuario nuevo, o avisa al titular si el email ya existe. No inicia
 * sesión: no hay token tras registrarse. El backend responde siempre 202 con
 * el mismo cuerpo fijo { detail }, exista o no el email — nunca UserOut.
 */
export function register(
  email: string,
  password: string,
  captchaToken: string
): Promise<{ detail: string }> {
  return apiPost<{ detail: string }>("/api/v1/auth/register", {
    email,
    password,
    captcha_token: captchaToken,
  });
}

/**
 * Login en dos pasos: el token se guarda primero (para que apiFetch pueda
 * enviarlo como Bearer) y luego se completa la sesión con fetchMe(). El
 * captcha se valida antes de comprobar la contraseña, así que un token
 * inválido devuelve 400 sin llegar a tocar la BD.
 */
export async function login(
  email: string,
  password: string,
  captchaToken: string
): Promise<AuthUser> {
  const { access_token } = await apiPost<TokenResponse>("/api/v1/auth/login", {
    email,
    password,
    captcha_token: captchaToken,
  });

  useAuthStore.getState().setSession(access_token, null);

  try {
    const me = await fetchMe();
    const user = toAuthUser(me);
    useAuthStore.getState().setSession(access_token, user);
    return user;
  } catch (err) {
    useAuthStore.getState().clearSession();
    throw err;
  }
}

export function fetchMe(): Promise<UserOut> {
  return apiGet<UserOut>("/api/v1/auth/me");
}

/**
 * Fase 1 de la recuperación de contraseña. El backend responde SIEMPRE 202,
 * exista el email o no, para no filtrar qué direcciones están registradas.
 * Un 400 solo llega si el captcha es inválido. No inicia sesión ni toca el
 * estado de auth.
 */
export function requestPasswordReset(
  email: string,
  captchaToken: string
): Promise<void> {
  return apiPost<void>("/api/v1/auth/password-reset/request", {
    email,
    captcha_token: captchaToken,
  });
}

/**
 * Fase 2: valida el código de 6 dígitos y establece la contraseña nueva en
 * una única llamada (por eso el email debe sobrevivir de una fase a la
 * otra). 204 = éxito; 400 genérico para código equivocado, caducado, ya
 * usado o intentos agotados — indistinguibles a propósito.
 */
export function confirmPasswordReset(
  email: string,
  code: string,
  newPassword: string
): Promise<void> {
  return apiPost<void>("/api/v1/auth/password-reset/confirm", {
    email,
    code,
    new_password: newPassword,
  });
}

/**
 * Fase 1 de la verificación de email, sin sesión (igual que
 * requestPasswordReset): el backend responde SIEMPRE 202, exista el email o
 * no, esté ya verificado o se haya superado el límite por hora — no filtra
 * nada de eso. Un 400 solo llega si el captcha es inválido. Ya no devuelve
 * 429 por esta vía.
 */
export function requestEmailVerification(
  email: string,
  captchaToken: string
): Promise<void> {
  return apiPost<void>("/api/v1/auth/verify-email/request", {
    email,
    captcha_token: captchaToken,
  });
}

/**
 * Fase 2: confirma el código de 6 dígitos, sin sesión (el email va en el
 * cuerpo). 204 sin cuerpo en éxito. 400 genérico para código equivocado,
 * caducado, ya usado o intentos agotados — indistinguibles a propósito,
 * igual que en el reset de contraseña.
 */
export function confirmEmailVerification(email: string, code: string): Promise<void> {
  return apiPost<void>("/api/v1/auth/verify-email/confirm", { email, code });
}

/**
 * Restaura la sesión al cargar la página, vía el refresh token en cookie
 * httpOnly (el navegador la manda solo, JS no puede leerla ni escribirla).
 * NUNCA lanza: "no había sesión" (401) es el resultado normal de un
 * visitante anónimo cargando la página, no un fallo. Cualquier otro error
 * (red caída, 5xx) también resuelve a clearSession() — mejor mostrar
 * "anónimo" y dejar que el usuario reintente (recargar, o ir a /login) que
 * dejar el status en "loading" para siempre.
 */
export async function refreshSession(): Promise<void> {
  try {
    const { access_token } = await apiPost<TokenResponse>("/api/v1/auth/refresh", undefined);
    useAuthStore.getState().setSession(access_token, null);
    const me = await fetchMe();
    useAuthStore.getState().setSession(access_token, toAuthUser(me));
  } catch {
    useAuthStore.getState().clearSession();
  }
}

/**
 * Revoca la sesión server-side (la familia entera de refresh tokens) y
 * limpia el estado local. Si la llamada de red falla, limpia igualmente en
 * el cliente: mejor un logout local que dejar al usuario sin poder salir.
 */
export async function logout(): Promise<void> {
  try {
    await apiPost("/api/v1/auth/logout", undefined);
  } catch {
    /* revocación server-side es best-effort; se limpia local igualmente */
  } finally {
    useAuthStore.getState().clearSession();
  }
}

/**
 * true si err es el 403 estructurado que /optimize y /retrain devuelven
 * cuando el email no está verificado: {"error": "email_not_verified", ...}.
 * apiFetch guarda el body crudo (texto) en err.message, no JSON parseado —
 * de ahí el try/catch: puede no ser JSON en absoluto (5xx de un proxy, etc).
 */
export function isEmailNotVerified(err: unknown): boolean {
  if (!(err instanceof ApiError) || err.status !== 403) return false;
  try {
    const body = JSON.parse(err.message) as { detail?: { error?: string } };
    return body.detail?.error === "email_not_verified";
  } catch {
    return false;
  }
}
