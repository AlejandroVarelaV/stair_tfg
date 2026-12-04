import type { BacktestResponse } from "@/lib/api/types";

/**
 * Rentabilidad titular de un backtest.
 *
 * Con aportaciones, la anualizada del motor se calcula sobre lo aportado y
 * no refleja la experiencia del inversor: la cifra titular pasa a ser el
 * MWR (TIR). Sin aportaciones — o si el motor no devolvió MWR — se usa la
 * anualizada de siempre. Lo comparten la tarjeta de métricas y el envío
 * del análisis de IA (campo `cagr`) para que ambos cuenten lo mismo.
 */
export function headlineReturn(
  result: Pick<BacktestResponse, "metrics" | "total_contributed_eur" | "mwr">,
): { value: number; isMwr: boolean } {
  const hasContributions = (result.total_contributed_eur ?? 0) > 0;
  if (hasContributions && result.mwr != null) {
    return { value: result.mwr, isMwr: true };
  }
  return { value: result.metrics.annualized_return, isMwr: false };
}
