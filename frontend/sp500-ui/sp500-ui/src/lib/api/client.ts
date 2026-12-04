import { getToken } from "@/lib/auth/store";

// En el browser las llamadas van a /api/... y Next.js las proxea al backend (rewrite en next.config.mjs).
// En SSR (server components / middleware) se llama directamente al backend.
const BASE_URL =
  typeof window !== "undefined"
    ? ""
    : (process.env.NEXT_PUBLIC_API_BASE_URL ?? "http://localhost:8000");

export class ApiError extends Error {
  constructor(
    public status: number,
    message: string,
    // Solo se rellena desde apiFetch al parsear la cabecera Retry-After de
    // una respuesta no-ok (forma numérica en segundos). Tercer parámetro
    // opcional a propósito: las llamadas `new ApiError(status, msg)` que ya
    // existían siguen compilando sin tocarse.
    public retryAfterSeconds?: number
  ) {
    super(message);
    this.name = "ApiError";
  }
}

// Retry-After en su forma numérica (segundos). Devuelve undefined si la
// cabecera falta, no es un entero, es negativa o supera las 24 h (86400 s).
// La forma HTTP-date del RFC no se implementa: el backend solo emite el
// entero.
function parseRetryAfterSeconds(raw: string | null): number | undefined {
  if (raw == null) return undefined;
  const trimmed = raw.trim();
  if (!/^\d+$/.test(trimmed)) return undefined;
  const n = Number(trimmed);
  if (!Number.isFinite(n) || n < 0 || n > 86400) return undefined;
  return n;
}

// Endpoints que NO deben disparar el reintento tras un 401: son el propio
// flujo de obtener/perder sesión (login, refresh, register, logout,
// password-reset, verify-email) o el /me que refreshSession() llama justo
// después de refrescar — reintentarlos ante un 401 dispararía un refresh de
// sí mismos o, en el caso de /me, podría encadenar un ciclo. Lista explícita
// (no un startsWith("/api/v1/auth/") negado) a propósito: así, cualquier
// endpoint NUEVO bajo /auth/ entra en el reintento por defecto, que es el
// caso seguro — hay que sacarlo de aquí a mano si de verdad no debe
// reintentarse.
//
// verify-email/request y verify-email/confirm son públicos (email + código
// en el cuerpo, sin Bearer), igual que password-reset: un 401 en ellos no
// significa "sesión caducada", así que reintentar tras un refresh no tiene
// sentido y solo retrasaría el error real.
const NO_RETRY_ON_401 = new Set([
  "/api/v1/auth/login",
  "/api/v1/auth/register",
  "/api/v1/auth/refresh",
  "/api/v1/auth/logout",
  "/api/v1/auth/password-reset/request",
  "/api/v1/auth/password-reset/confirm",
  "/api/v1/auth/verify-email/request",
  "/api/v1/auth/verify-email/confirm",
  "/api/v1/auth/me",
]);

// Single-flight: si varias queries reciben 401 a la vez (p.ej. el panel de
// optimización dispara 5), deben compartir UNA sola llamada a /refresh en
// vez de una por cada una. La promesa en vuelo se reutiliza mientras dure
// y se limpia al resolver (éxito o fallo).
let refreshInFlight: Promise<void> | null = null;

function refreshOnce(): Promise<void> {
  if (!refreshInFlight) {
    // Import perezoso (no estático) para no crear un ciclo de módulo
    // client.ts <-> auth/api.ts en tiempo de carga: auth/api.ts usa
    // apiGet/apiPost de este fichero. refreshSession() solo se necesita de
    // verdad cuando llega un 401, no en cada carga de página.
    refreshInFlight = import("@/lib/auth/api")
      .then(({ refreshSession }) => refreshSession())
      .finally(() => {
        refreshInFlight = null;
      });
  }
  return refreshInFlight;
}

function buildHeaders(init?: RequestInit): HeadersInit {
  const token = getToken();
  return {
    "Content-Type": "application/json",
    ...(token ? { Authorization: `Bearer ${token}` } : {}),
    ...init?.headers,
  };
}

export async function apiFetch<T>(
  path: string,
  init?: RequestInit,
  _isRetry = false
): Promise<T> {
  const res = await fetch(`${BASE_URL}${path}`, {
    headers: buildHeaders(init),
    ...init,
  });

  // Un solo reintento tras refrescar — nunca en los endpoints de
  // NO_RETRY_ON_401 (evita que un 401 en /refresh o /login dispare un
  // refresh de sí mismo) ni en el propio reintento (_isRetry corta el bucle).
  if (res.status === 401 && !_isRetry && !NO_RETRY_ON_401.has(path)) {
    await refreshOnce();
    return apiFetch<T>(path, init, true);
  }

  if (!res.ok) {
    const text = await res.text().catch(() => res.statusText);
    throw new ApiError(
      res.status,
      text,
      parseRetryAfterSeconds(res.headers.get("Retry-After"))
    );
  }

  // 204 No Content (p.ej. POST /auth/logout) no tiene body que parsear.
  if (res.status === 204) {
    return undefined as T;
  }

  return res.json() as Promise<T>;
}

/**
 * Extrae el campo "detail" (cuando es un string plano) del body de un
 * ApiError. FastAPI serializa HTTPException(detail="X") como {"detail": "X"};
 * sin este helper, mostrar err.message directamente imprime ese JSON crudo
 * en vez del texto real. Si detail es un objeto estructurado (p.ej.
 * {error, reason, ...}), no hay string plano que extraer y se devuelve el
 * fallback. Misma lógica que extractDetail() en login/page.tsx, aquí
 * compartida para los flujos que la necesitan en más de un sitio.
 */
export function apiErrorMessage(err: unknown, fallback: string): string {
  if (err instanceof ApiError) {
    try {
      const parsed = JSON.parse(err.message) as { detail?: unknown };
      if (typeof parsed.detail === "string") return parsed.detail;
    } catch {
      /* body no era JSON */
    }
  }
  return fallback;
}

export function isUnauthorized(err: unknown): boolean {
  return err instanceof ApiError && err.status === 401;
}

export interface RateLimitInfo {
  reason: string;
  retryAfterSeconds: number | null;
}

/**
 * Interpreta un 429 con el mismo contrato que /optimize (ver
 * api/routers/optimization.py): detail = {error, reason, retry_after_sec}.
 * El Retry-After de la cabecera (ya parseado en err.retryAfterSeconds) manda
 * sobre retry_after_sec del body si ambos vienen informados. Si el body no
 * trae "reason" (o no es JSON), se asume "busy": ante un 429 sin más
 * contexto es más seguro tratarlo como transitorio que como límite diario
 * (que induciría un mensaje de "vuelve en N horas" potencialmente falso).
 */
export function getRateLimitInfo(err: unknown): RateLimitInfo | null {
  if (!(err instanceof ApiError) || err.status !== 429) return null;
  let reason = "busy";
  let bodyRetry: number | undefined;
  try {
    const body = JSON.parse(err.message) as {
      detail?: { reason?: string; retry_after_sec?: number };
    };
    if (body.detail?.reason) reason = body.detail.reason;
    bodyRetry = body.detail?.retry_after_sec;
  } catch {
    /* body no era JSON */
  }
  return { reason, retryAfterSeconds: err.retryAfterSeconds ?? bodyRetry ?? null };
}

export function apiGet<T>(path: string) {
  return apiFetch<T>(path, { method: "GET" });
}

export function apiPost<T>(path: string, body: unknown) {
  return apiFetch<T>(path, {
    method: "POST",
    body: JSON.stringify(body),
  });
}

export function apiDelete<T>(path: string) {
  return apiFetch<T>(path, { method: "DELETE" });
}
