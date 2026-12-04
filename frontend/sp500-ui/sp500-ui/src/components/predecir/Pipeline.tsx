"use client";

import { useTranslations } from "next-intl";
import { DataPiece } from "./DataPiece";
import { ModelPiece } from "./ModelPiece";
import { TrainPiece } from "./TrainPiece";
import { PieceConnector } from "./PieceConnector";
import type { PipelineState } from "@/app/[locale]/(app)/predecir/page";

interface Props {
  state: PipelineState;
  onChange: (next: PipelineState) => void;
  onTrain: () => void;
  onPredict: () => void;
  isTraining: boolean;
  mode: "predict" | "train";
  toggleNuevoEntrenamiento: boolean;
  onToggleNuevoEntrenamiento: (v: boolean) => void;
  hyperparamsDirty: boolean;
  onReset: () => void;
}

export function Pipeline({
  state,
  onChange,
  onTrain,
  onPredict,
  isTraining,
  mode,
  toggleNuevoEntrenamiento,
  onToggleNuevoEntrenamiento,
  hyperparamsDirty,
  onReset,
}: Props) {
  const t = useTranslations("predecir.pipeline");

  return (
    <section
      aria-label={t("ariaLabel")}
      className="flex flex-col lg:flex-row items-stretch gap-4 lg:gap-0 lg:items-center"
    >
      <div className="flex-1 min-w-0">
        <DataPiece
          ticker={state.ticker}
          granularity={state.granularity}
          horizon={state.horizon}
          onChange={(patch) => onChange({ ...state, ...patch })}
        />
      </div>

      <PieceConnector />

      <div className="flex-1 min-w-0">
        <ModelPiece
          modelName={state.modelName}
          taskType={state.taskType}
          nSplits={state.nSplits}
          params={state.params}
          expertMode={state.expertMode}
          granularity={state.granularity}
          horizon={state.horizon}
          mode={mode}
          onChange={(patch) => onChange({ ...state, ...patch })}
        />
      </div>

      <PieceConnector />

      <div className="flex-1 min-w-0">
        <TrainPiece
          onTrain={onTrain}
          onPredict={onPredict}
          isTraining={isTraining}
          mode={mode}
          toggleNuevoEntrenamiento={toggleNuevoEntrenamiento}
          onToggleNuevoEntrenamiento={onToggleNuevoEntrenamiento}
          hyperparamsDirty={hyperparamsDirty}
          onReset={onReset}
          summary={{
            ticker: state.ticker,
            modelName: state.modelName,
            horizon: state.horizon,
            granularity: state.granularity,
          }}
        />
      </div>
    </section>
  );
}

Pipeline.displayName = "Pipeline";
