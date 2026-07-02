import type { ModelPerformanceItem } from "@/lib/api/types";

export type HorizonState = "degenerate" | "low_signal" | "ok" | "unknown";

export function getHorizonState(
  item: ModelPerformanceItem | null | undefined
): HorizonState {
  if (item == null)              return "unknown";
  if (item.is_degenerate === true) return "degenerate";
  if (item.low_signal === true)    return "low_signal";
  return "ok";
}
