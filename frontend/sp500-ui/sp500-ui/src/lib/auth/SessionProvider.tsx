"use client";

import { useEffect, useRef, type ReactNode } from "react";
import { refreshSession } from "@/lib/auth/api";

/**
 * Restaura la sesión al cargar la app: una única llamada a refreshSession()
 * (POST /api/v1/auth/refresh vía cookie httpOnly) que resuelve el status
 * del store de "loading" a "authenticated" o "anonymous".
 *
 * useRef en vez de un simple useEffect sin guarda: en dev, React 18
 * StrictMode monta los componentes dos veces para detectar efectos no
 * idempotentes. Sin la guarda, eso dispararía dos refresh (y dos rotaciones
 * de refresh token) por cada carga de página.
 */
export function SessionProvider({ children }: { children: ReactNode }) {
  const didRun = useRef(false);

  useEffect(() => {
    if (didRun.current) return;
    didRun.current = true;
    void refreshSession();
  }, []);

  return <>{children}</>;
}
