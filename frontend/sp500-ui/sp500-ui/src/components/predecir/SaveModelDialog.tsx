"use client";

import { useState } from "react";
import { useTranslations } from "next-intl";
import { Card, Button } from "@/components/common";
import { useAppStore } from "@/lib/theme/store";
import { X } from "lucide-react";
import type { PipelineState } from "@/app/[locale]/(app)/predecir/page";
import type { RetrainStatusResponse, SavedModelConfig } from "@/lib/api/types";

function generateId(): string {
  if (typeof crypto !== "undefined" && "randomUUID" in crypto) {
    return crypto.randomUUID();
  }
  return `m_${Math.random().toString(36).slice(2, 10)}_${Date.now()}`;
}

interface Props {
  state: PipelineState;
  status: RetrainStatusResponse;
  onClose: () => void;
}

export function SaveModelDialog({ state, status, onClose }: Props) {
  const t = useTranslations("predecir.save");
  const addSavedModel = useAppStore((s) => s.addSavedModel);

  const defaultLabel = `${state.modelName}-h${state.horizon}-${new Date()
    .toISOString()
    .slice(0, 10)}`;
  const [label, setLabel] = useState(defaultLabel);

  function handleSave() {
    const result = status.result ?? {};
    const oosMetrics = ((result.oos_metrics ?? {}) as Record<string, number>);
    const config: SavedModelConfig = {
      id: generateId(),
      label: label.trim() || `model-${Date.now()}`,
      ticker: state.ticker,
      model_name: state.modelName,
      granularity: state.granularity,
      horizon: state.horizon,
      n_splits: state.nSplits,
      params: state.params,
      result: {
        directional_acc:
          typeof result.directional_acc === "number"
            ? result.directional_acc
            : 0,
        rmse: oosMetrics.rmse ?? null,
        mae: oosMetrics.mae ?? null,
        trained_at: status.completed_at ?? new Date().toISOString(),
      },
      saved_at: new Date().toISOString(),
    };
    addSavedModel(config);
    onClose();
  }

  return (
    <div
      className="fixed inset-0 z-50 flex items-center justify-center p-4"
      role="dialog"
      aria-modal="true"
      onClick={onClose}
    >
      <div className="absolute inset-0 bg-black/60 backdrop-blur-sm" />
      <Card
        padding="md"
        className="relative z-10 w-full max-w-md"
        onClick={(e) => e.stopPropagation()}
      >
        <header className="flex items-baseline justify-between mb-4">
          <h3 className="font-display text-lg font-bold text-[var(--text-primary)]">
            {t("title")}
          </h3>
          <button onClick={onClose} aria-label={t("close")}>
            <X size={18} className="text-[var(--text-muted)]" />
          </button>
        </header>

        <p className="text-sm text-[var(--text-muted)] mb-4">
          {t("description")}
        </p>

        <label className="block text-[11px] uppercase tracking-widest text-[var(--text-muted)] mb-1.5 font-display font-semibold">
          {t("nameLabel")}
        </label>
        <input
          type="text"
          value={label}
          onChange={(e) => setLabel(e.target.value)}
          className="w-full rounded-md bg-[var(--bg-input)] border border-[var(--border)] px-3 py-2 text-sm font-mono text-[var(--text-primary)] mb-4"
          autoFocus
        />

        <div className="flex justify-end gap-2">
          <Button variant="ghost" size="md" onClick={onClose}>
            {t("cancel")}
          </Button>
          <Button
            variant="primary"
            size="md"
            onClick={handleSave}
            disabled={!label.trim()}
          >
            {t("save")}
          </Button>
        </div>
      </Card>
    </div>
  );
}

SaveModelDialog.displayName = "SaveModelDialog";
