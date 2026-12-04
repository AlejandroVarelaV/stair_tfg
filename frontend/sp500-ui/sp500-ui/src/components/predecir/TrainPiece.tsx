"use client";

import { useTranslations } from "next-intl";
import { Zap, TrendingUp } from "lucide-react";
import { PipelinePiece } from "./PipelinePiece";
import { Button } from "@/components/common";

interface Props {
  onTrain: () => void;
  onPredict: () => void;
  isTraining: boolean;
  mode: "predict" | "train";
  toggleNuevoEntrenamiento: boolean;
  onToggleNuevoEntrenamiento: (v: boolean) => void;
  hyperparamsDirty: boolean;
  onReset: () => void;
  summary: {
    ticker: string;
    modelName: string;
    horizon: number;
    granularity: string;
  };
}

export function TrainPiece({
  onTrain,
  onPredict,
  isTraining,
  mode,
  toggleNuevoEntrenamiento,
  onToggleNuevoEntrenamiento,
  hyperparamsDirty,
  onReset,
  summary,
}: Props) {
  const t = useTranslations("predecir.pieces.train");
  const tFamilies = useTranslations("modelos.families");

  const isPredict = mode === "predict";

  return (
    <PipelinePiece
      title={isPredict ? t("titlePredict") : t("title")}
      subtitle={isPredict ? t("subtitlePredict") : t("subtitle")}
      icon={isPredict ? <TrendingUp size={18} /> : <Zap size={18} />}
      accent="train"
    >
      <div className="text-xs space-y-1.5">
        <SummaryLine
          label={t("summary.model")}
          value={tFamilies(summary.modelName as Parameters<typeof tFamilies>[0])}
        />
        <SummaryLine label={t("summary.ticker")} value={summary.ticker} />
        <SummaryLine
          label={t("summary.horizon")}
          value={`${summary.horizon} ${t("summary.days")}`}
        />
        <SummaryLine
          label={t("summary.granularity")}
          value={summary.granularity}
        />
      </div>

      <div className="flex-1" />

      {/* Toggle: Nuevo entrenamiento */}
      <div className="space-y-1">
        <label className="flex items-center gap-2 cursor-pointer select-none">
          <input
            type="checkbox"
            checked={toggleNuevoEntrenamiento}
            disabled={isTraining}
            onChange={(e) => onToggleNuevoEntrenamiento(e.target.checked)}
            className="w-4 h-4 cursor-pointer accent-[var(--accent)] disabled:cursor-not-allowed"
          />
          <span className="text-xs text-[var(--text-primary)] font-display font-semibold">
            {t("toggleLabel")}
          </span>
        </label>

        {/* Dirty hint: params were edited but toggle is off */}
        {hyperparamsDirty && !toggleNuevoEntrenamiento && (
          <p className="text-[10px] text-[var(--text-muted)] italic pl-6">
            {t("dirtyHint")}
          </p>
        )}
      </div>

      <Button
        variant="primary"
        size="lg"
        onClick={isPredict ? onPredict : onTrain}
        disabled={isTraining}
        loading={isTraining}
        className="w-full"
      >
        {isPredict
          ? t("startPredict")
          : isTraining
          ? t("training")
          : t("startTrain")}
      </Button>

      <div className="pt-2 border-t border-[var(--border)]">
        <button
          type="button"
          onClick={onReset}
          disabled={isTraining}
          className="w-full mt-2 py-2 rounded-md text-xs font-ui font-medium text-[var(--text-muted)] border border-[var(--border)] bg-transparent hover:text-[var(--text-primary)] hover:border-[var(--accent)] transition-colors duration-150 disabled:opacity-50 disabled:cursor-not-allowed"
        >
          {t("reset")}
        </button>
      </div>
    </PipelinePiece>
  );
}

function SummaryLine({
  label,
  value,
}: {
  label: string;
  value: string;
}) {
  return (
    <div className="flex justify-between gap-2">
      <span className="text-[var(--text-muted)] truncate">{label}</span>
      <span className="font-mono text-[var(--text-primary)] truncate">{value}</span>
    </div>
  );
}
