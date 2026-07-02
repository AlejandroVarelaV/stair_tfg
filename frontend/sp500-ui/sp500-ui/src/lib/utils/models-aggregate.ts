import type { ModelPerformanceItem } from "@/lib/api/types";
import { tieBreakerSort, type TaskType, type TieBreakerInfo } from "./models-tiebreaker";

export interface AggregatedModel {
  model_name: string;
  task_type: TaskType;
  byHorizon: {
    h1?: ModelPerformanceItem;
    h5?: ModelPerformanceItem;
    h21?: ModelPerformanceItem;
  };
  /** Mejor Sharpe OOS entre los 3 horizontes (criterio primario de ranking) */
  bestSharpe: number | null;
  bestHorizon: 1 | 5 | 21 | null;
  /** Información de qué métrica desempató en el ranking global (si la hubo) */
  tiebreakerInfo: TieBreakerInfo | null;
}

function dedupeLatest(items: ModelPerformanceItem[]): Map<string, ModelPerformanceItem> {
  const map = new Map<string, ModelPerformanceItem>();
  for (const item of items) {
    const existing = map.get(item.model_name);
    if (!existing || item.trained_at > existing.trained_at) {
      map.set(item.model_name, item);
    }
  }
  return map;
}

function horizonKey(h: 1 | 5 | 21): "h1" | "h5" | "h21" {
  return `h${h}` as "h1" | "h5" | "h21";
}

/**
 * Agrupa los modelos por nombre y aplica la jerarquía de desempate.
 *
 * Estrategia:
 * 1. Cada modelo tiene hasta 3 entradas (h1, h5, h21).
 *    La jerarquía elige el horizonte donde el modelo "más brilla".
 * 2. Después ordena los modelos entre sí dentro de su task_type.
 */
export function aggregateAcrossHorizons(
  h1: ModelPerformanceItem[] = [],
  h5: ModelPerformanceItem[] = [],
  h21: ModelPerformanceItem[] = []
): AggregatedModel[] {
  const m1 = dedupeLatest(h1);
  const m5 = dedupeLatest(h5);
  const m21 = dedupeLatest(h21);

  const allNames = new Set<string>([...m1.keys(), ...m5.keys(), ...m21.keys()]);

  const aggregated: AggregatedModel[] = [];

  for (const name of allNames) {
    const byHorizon = {
      h1:  m1.get(name),
      h5:  m5.get(name),
      h21: m21.get(name),
    };

    const taskType =
      (byHorizon.h1?.task_type ??
        byHorizon.h5?.task_type ??
        byHorizon.h21?.task_type ??
        "regression") as TaskType;

    // Elegir "mejor horizonte" para este modelo usando la jerarquía
    const ownItems: { item: ModelPerformanceItem; h: 1 | 5 | 21 }[] = [];
    if (byHorizon.h1)  ownItems.push({ item: byHorizon.h1,  h: 1  });
    if (byHorizon.h5)  ownItems.push({ item: byHorizon.h5,  h: 5  });
    if (byHorizon.h21) ownItems.push({ item: byHorizon.h21, h: 21 });

    if (ownItems.length === 0) continue;

    // §6.1 (E3.1): excluir horizontes degenerados del cómputo de bestSharpe/bestHorizon.
    // Si todos los horizontes son degenerados, bestSharpe = null → modelo excluido de la corona.
    const eligibleItems = ownItems.filter((o) => o.item.is_degenerate !== true);
    let bestSharpe: number | null = null;
    let bestHorizonH: 1 | 5 | 21 | null = null;

    if (eligibleItems.length > 0) {
      const { sorted } = tieBreakerSort(eligibleItems.map((o) => o.item), taskType);
      const bestItem  = sorted[0];
      const bestEntry = eligibleItems.find((o) => o.item === bestItem)!;
      bestSharpe   = bestItem.oos_metrics.sharpe_ratio_oos ?? null;
      bestHorizonH = bestEntry.h;
    }

    aggregated.push({
      model_name: name,
      task_type: taskType,
      byHorizon,
      bestSharpe,
      bestHorizon: bestHorizonH,
      tiebreakerInfo: null,
    });
  }

  // Ordenar entre modelos del mismo task_type
  const reg = aggregated.filter((a) => a.task_type === "regression");
  const clf = aggregated.filter((a) => a.task_type === "classification");

  const makeSynthetic = (a: AggregatedModel): ModelPerformanceItem => {
    const bh = a.bestHorizon;
    const item = bh !== null ? a.byHorizon[horizonKey(bh)] : undefined;
    return {
      model_name: a.model_name,
      task_type: a.task_type,
      directional_acc: item?.directional_acc ?? 0,
      oos_metrics: {
        sharpe_ratio_oos:     a.bestSharpe ?? null,
        directional_accuracy: item?.oos_metrics.directional_accuracy ?? 0,
        mae:         item?.oos_metrics.mae         ?? null,
        rmse:        item?.oos_metrics.rmse        ?? null,
        r2:          item?.oos_metrics.r2          ?? null,
        roc_auc:     item?.oos_metrics.roc_auc     ?? null,
        mcc:         item?.oos_metrics.mcc         ?? null,
        brier_score: item?.oos_metrics.brier_score ?? null,
      },
      trained_at: "",
      n_train_samples: 0,
    };
  };

  const regSorted = tieBreakerSort(reg.map(makeSynthetic), "regression");
  const clfSorted = tieBreakerSort(clf.map(makeSynthetic), "classification");

  for (const a of reg) {
    a.tiebreakerInfo = regSorted.decidedByPerItem.get(a.model_name) ?? null;
  }
  for (const a of clf) {
    a.tiebreakerInfo = clfSorted.decidedByPerItem.get(a.model_name) ?? null;
  }

  // Orden final: regression primero, classification después
  const regOrdered = regSorted.sorted.map(
    (s) => reg.find((a) => a.model_name === s.model_name)!
  );
  const clfOrdered = clfSorted.sorted.map(
    (s) => clf.find((a) => a.model_name === s.model_name)!
  );

  return [...regOrdered, ...clfOrdered];
}
