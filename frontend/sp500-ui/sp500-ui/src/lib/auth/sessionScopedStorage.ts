/**
 * Claves de sessionStorage con datos de la cuenta en sesión. Sobreviven a
 * cambios de idioma/tema (remount de la página), pero NO deben sobrevivir a
 * la sesión: clearSession() las borra, así que al cerrar sesión y entrar con
 * otra cuenta no reaparece la simulación de la anterior.
 *
 * Cualquier clave nueva con datos del usuario va aquí, no como literal suelto
 * en el componente.
 */
export const BACKTEST_RESULT_KEY = "backtest_last_result";
export const BACKTEST_FORM_KEY = "backtest_last_form";

const SESSION_SCOPED_KEYS = [BACKTEST_RESULT_KEY, BACKTEST_FORM_KEY] as const;

export function clearSessionScopedStorage(): void {
  try {
    for (const key of SESSION_SCOPED_KEYS) sessionStorage.removeItem(key);
  } catch {
    /* SSR o storage bloqueado (modo privado) — nada que borrar */
  }
}
