import type { ModelPerformanceItem } from "@/lib/api/types";

/**
 * Jerarquía de métricas para desempate, con respaldo académico:
 *
 * Regression  (Lo 2002 → Pesaran-Timmermann 1992 → Hyndman-Koehler 2006 → R²):
 *   1. sharpe_ratio_oos     DESC  (retorno ajustado por riesgo — criterio de optimización del sistema)
 *   2. directional_accuracy DESC  (acertar la dirección importa más que el valor)
 *   3. mae                  ASC   (penaliza fallos sin amplificar outliers)
 *   4. rmse                 ASC   (penaliza outliers, segundo orden)
 *
 * Classification (Lo 2002 → Pesaran-Timmermann 1992 → Hanley-McNeil 1982 → Matthews 1975 → Brier 1950):
 *   1. sharpe_ratio_oos     DESC  (mismo criterio que model_runs_best, coherencia con serving)
 *   2. directional_accuracy DESC  (= accuracy en binario)
 *   3. roc_auc              DESC  (umbral-independiente)
 *   4. mcc                  DESC  (robusto a desbalance)
 */

export type TaskType = "regression" | "classification";

export interface TieBreakerInfo {
  /** Métrica que decidió el orden (null si fue sharpe_ratio_oos puro) */
  decidedBy:
    | "sharpe_ratio_oos"
    | "directional_accuracy"
    | "mae"
    | "rmse"
    | "r2"
    | "roc_auc"
    | "mcc"
    | "brier_score";
  /** Valor de esa métrica para este modelo */
  value: number | null;
}

const REG_HIERARCHY = [
  { key: "sharpe_ratio_oos",     dir: "DESC" as const },
  { key: "directional_accuracy", dir: "DESC" as const },
  { key: "mae",                  dir: "ASC"  as const },
  { key: "rmse",                 dir: "ASC"  as const },
];

const CLF_HIERARCHY = [
  { key: "sharpe_ratio_oos",     dir: "DESC" as const },
  { key: "directional_accuracy", dir: "DESC" as const },
  { key: "roc_auc",              dir: "DESC" as const },
  { key: "mcc",                  dir: "DESC" as const },
];

function getMetric(item: ModelPerformanceItem, key: string): number | null {
  if (key === "directional_accuracy") return item.directional_acc ?? null;
  const v = (item.oos_metrics as unknown as Record<string, number | null | undefined>)[key];
  return v ?? null;
}

/**
 * Compara dos modelos según jerarquía. Devuelve negativo si A va antes (mejor).
 * Modelos con todas las métricas null quedan al final.
 *
 * epsilon = 1e-9 evita que diferencias en la 15ª decimal flotante
 * causen "desempates fantasma".
 */
function compareByHierarchy(
  a: ModelPerformanceItem,
  b: ModelPerformanceItem,
  hierarchy: readonly { key: string; dir: "ASC" | "DESC" }[],
  epsilon = 1e-9
): { cmp: number; decidedBy: string } {
  for (const { key, dir } of hierarchy) {
    const va = getMetric(a, key);
    const vb = getMetric(b, key);

    if (va === null && vb === null) continue;
    if (va === null) return { cmp: 1,  decidedBy: key };
    if (vb === null) return { cmp: -1, decidedBy: key };

    const diff = va - vb;
    if (Math.abs(diff) < epsilon) continue;

    return {
      cmp: dir === "DESC" ? -diff : diff,
      decidedBy: key,
    };
  }
  return { cmp: 0, decidedBy: hierarchy[0].key };
}

/**
 * Ordena un array de modelos del MISMO task_type según la jerarquía,
 * y devuelve además qué métrica desempató cada par adyacente.
 */
export function tieBreakerSort(
  items: ModelPerformanceItem[],
  taskType: TaskType
): { sorted: ModelPerformanceItem[]; decidedByPerItem: Map<string, TieBreakerInfo> } {
  const hierarchy = taskType === "regression" ? REG_HIERARCHY : CLF_HIERARCHY;
  const sorted = [...items].sort((a, b) => compareByHierarchy(a, b, hierarchy).cmp);

  const decidedByPerItem = new Map<string, TieBreakerInfo>();

  for (let i = 1; i < sorted.length; i++) {
    const prev = sorted[i - 1];
    const curr = sorted[i];
    const { decidedBy } = compareByHierarchy(prev, curr, hierarchy);
    if (decidedBy !== "sharpe_ratio_oos") {
      decidedByPerItem.set(curr.model_name, {
        decidedBy: decidedBy as TieBreakerInfo["decidedBy"],
        value: getMetric(curr, decidedBy),
      });
    }
  }

  return { sorted, decidedByPerItem };
}

export const ACADEMIC_CITATIONS: Record<string, string> = {
  sharpe_ratio_oos:     "Lo (2002) — The Statistics of Sharpe Ratios, FAJ 58(4)",
  directional_accuracy: "Pesaran & Timmermann (1992)",
  mae:                  "Hyndman & Koehler (2006)",
  rmse:                 "métrica clásica RMSE",
  r2:                   "coeficiente de determinación",
  roc_auc:              "Hanley & McNeil (1982)",
  mcc:                  "Matthews (1975)",
  brier_score:          "Brier (1950)",
};
