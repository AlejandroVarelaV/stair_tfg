"use client";

import { useAuthStore, type AuthStatus } from "@/lib/auth/store";

/**
 * Tri-estado reactivo de la sesión: "loading" | "authenticated" | "anonymous".
 *
 * Antes exponía un booleano (useRequireAuth) leyendo `user !== null`, lo
 * cual era la causa del bug de sesión a medias: al recargar, `user` volvía
 * de localStorage antes de que hubiera un token real, así que la UI creía
 * estar autenticada y disparaba llamadas que la API rechazaba con 401. La
 * fuente de verdad ahora es el status del store, que solo pasa a
 * "authenticated" cuando hay un token real en memoria.
 *
 * Para gates de acción/`enabled` de queries donde "aún no lo sé" (loading)
 * debe comportarse igual que "no hay sesión" (anonymous) — es decir, no
 * disparar nada — basta con derivar `status === "authenticated"` en el
 * punto de consumo. Para decidir QUÉ pintar (nada / invitación a login /
 * contenido) hace falta el tri-estado completo, no ese booleano colapsado.
 */
export function useAuthStatus(): AuthStatus {
  return useAuthStore((s) => s.status);
}
