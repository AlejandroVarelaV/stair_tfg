"use client";

import { useEffect, useRef } from "react";

// Cloudflare Turnstile se carga con una etiqueta <script>, no con un paquete
// npm (ver restricciones de la tarea). El script se inyecta una sola vez:
// scriptPromise vive a nivel de módulo, así que aunque este componente se
// monte y desmonte varias veces (p. ej. al ir y volver de la fase 2) el
// <script> no se vuelve a añadir.

interface TurnstileApi {
  render: (el: HTMLElement, opts: Record<string, unknown>) => string;
  reset: (id?: string) => void;
  remove: (id?: string) => void;
}

declare global {
  interface Window {
    turnstile?: TurnstileApi;
  }
}

const SCRIPT_SRC =
  "https://challenges.cloudflare.com/turnstile/v0/api.js?render=explicit";

let scriptPromise: Promise<void> | null = null;

function loadTurnstileScript(): Promise<void> {
  if (typeof window === "undefined") return Promise.resolve();
  if (window.turnstile) return Promise.resolve();
  if (scriptPromise) return scriptPromise;

  scriptPromise = new Promise<void>((resolve, reject) => {
    const existing = document.querySelector<HTMLScriptElement>(
      `script[src="${SCRIPT_SRC}"]`
    );
    if (existing) {
      existing.addEventListener("load", () => resolve());
      existing.addEventListener("error", () =>
        reject(new Error("turnstile script failed to load"))
      );
      return;
    }
    const script = document.createElement("script");
    script.src = SCRIPT_SRC;
    script.async = true;
    script.defer = true;
    script.onload = () => resolve();
    script.onerror = () => {
      scriptPromise = null;
      reject(new Error("turnstile script failed to load"));
    };
    document.head.appendChild(script);
  });

  return scriptPromise;
}

// Si el script no ha montado el widget en este plazo (red bloqueada,
// bloqueador de anuncios que deja el <script> colgado sin disparar ni load
// ni error), se considera fallo de carga igualmente.
const LOAD_TIMEOUT_MS = 10_000;

interface TurnstileWidgetProps {
  siteKey: string;
  /** Recibe el token del callback, o null cuando expira / falla / se resetea. */
  onToken: (token: string | null) => void;
  /**
   * Cada vez que este número cambia (y no es 0) el widget se resetea: los
   * tokens de Turnstile son de un solo uso, así que hay que pedir uno nuevo
   * tras un envío fallido.
   */
  resetSignal: number;
  /**
   * Se invoca cuando el script de Turnstile no llega a cargar, o cuando
   * pasan LOAD_TIMEOUT_MS sin que el widget se haya montado. No es una señal
   * para habilitar el envío sin token — solo para avisar al usuario de que
   * la verificación de seguridad no está disponible.
   */
  onLoadError?: () => void;
}

export function TurnstileWidget({
  siteKey,
  onToken,
  resetSignal,
  onLoadError,
}: TurnstileWidgetProps) {
  const containerRef = useRef<HTMLDivElement>(null);
  const widgetIdRef = useRef<string | null>(null);
  // onToken/onLoadError pueden cambiar de identidad en cada render del
  // padre; guardarlos en un ref evita re-renderizar el widget por ese motivo.
  const onTokenRef = useRef(onToken);
  onTokenRef.current = onToken;
  const onLoadErrorRef = useRef(onLoadError);
  onLoadErrorRef.current = onLoadError;

  useEffect(() => {
    let cancelled = false;

    const timeoutId = setTimeout(() => {
      if (!cancelled && widgetIdRef.current === null) {
        onLoadErrorRef.current?.();
      }
    }, LOAD_TIMEOUT_MS);

    loadTurnstileScript()
      .then(() => {
        if (cancelled || !containerRef.current || !window.turnstile) return;
        if (widgetIdRef.current !== null) return;
        widgetIdRef.current = window.turnstile.render(containerRef.current, {
          sitekey: siteKey,
          callback: (token: string) => onTokenRef.current(token),
          "error-callback": () => onTokenRef.current(null),
          "expired-callback": () => onTokenRef.current(null),
        });
      })
      .catch(() => {
        onTokenRef.current(null);
        onLoadErrorRef.current?.();
      });

    return () => {
      cancelled = true;
      clearTimeout(timeoutId);
      if (widgetIdRef.current !== null && window.turnstile) {
        try {
          window.turnstile.remove(widgetIdRef.current);
        } catch {
          /* el widget ya no existía */
        }
        widgetIdRef.current = null;
      }
    };
  }, [siteKey]);

  useEffect(() => {
    if (resetSignal === 0) return;
    if (widgetIdRef.current !== null && window.turnstile) {
      window.turnstile.reset(widgetIdRef.current);
      onTokenRef.current(null);
    }
  }, [resetSignal]);

  return <div ref={containerRef} className="flex justify-center" />;
}
