"use client";

import { create } from "zustand";
import { clearSessionScopedStorage } from "@/lib/auth/sessionScopedStorage";

export interface AuthUser {
  email: string;
  is_verified: boolean;
}

/**
 * "loading"       — aún no se sabe: SessionProvider está resolviendo el
 *                    refresh silencioso al cargar la página. SIEMPRE existe
 *                    esta ventana entre el primer render y esa respuesta.
 * "authenticated" — hay un access token válido en memoria.
 * "anonymous"      — se intentó restaurar sesión (o no había cookie) y no
 *                    hay ninguna.
 *
 * No colapsar esto a un booleano en el punto de consumo si hace falta
 * distinguir "aún no lo sé" de "no hay sesión" — un booleano obliga a
 * mentir en la ventana de loading.
 */
export type AuthStatus = "loading" | "authenticated" | "anonymous";

interface AuthState {
  token: string | null;
  user: AuthUser | null;
  status: AuthStatus;
  setSession: (token: string, user: AuthUser | null) => void;
  clearSession: () => void;
}

// Memoria pura — SIN persist. El token nunca toca localStorage/sessionStorage
// (evita exponerlo a XSS) y `user` tampoco: persistirlo era la causa del bug
// de sesión a medias (user "recordado" sin token real tras recargar). La
// sesión se restaura al cargar vía el refresh token en cookie httpOnly
// (SessionProvider -> refreshSession()), no leyendo storage local.
export const useAuthStore = create<AuthState>()((set) => ({
  token: null,
  user: null,
  status: "loading",
  setSession: (token, user) => set({ token, user, status: "authenticated" }),
  // Punto único por el que muere cualquier sesión (logout explícito, refresh
  // fallido tras un 401, login a medias, verificación de email): borra aquí
  // también los datos de la cuenta en sessionStorage, antes del set() para
  // que los componentes que reaccionen al cambio de status ya lo lean vacío.
  clearSession: () => {
    clearSessionScopedStorage();
    set({ token: null, user: null, status: "anonymous" });
  },
}));

export function getToken(): string | null {
  return useAuthStore.getState().token;
}
