"use client";

import { useState, useEffect } from "react";
import { useTranslations } from "next-intl";
import { useSearchParams } from "next/navigation";
import { Pipeline } from "@/components/predecir/Pipeline";
import { PredictionResults } from "@/components/predecir/PredictionResults";
import { PredictResults } from "@/components/predecir/PredictResults";
import { TrainProgress } from "@/components/predecir/TrainProgress";
import {
  useRetrainMutation,
  useRetrainStatus,
  useModelsPerformance,
} from "@/lib/api/hooks";
import type { RetrainRequest } from "@/lib/api/types";

export interface PipelineState {
  ticker: string;
  granularity: "daily" | "weekly" | "monthly";
  horizon: number;
  modelName: string;
  taskType: "regression" | "classification";
  nSplits: number;
  params: Record<string, unknown>;
  expertMode: boolean;
  /** Snapshot of params when the model was last loaded — used for dirty detection. */
  defaultParams: Record<string, unknown>;
}

const VALID_HORIZONS = [1, 5, 21] as const;

export default function PredecirPage() {
  const t = useTranslations("predecir");
  const tProgress = useTranslations("predecir.progress");
  const search = useSearchParams();

  const initialModel = search.get("model") ?? "ridge";

  const [state, setState] = useState<PipelineState>({
    ticker: "SPY",
    granularity: "daily",
    horizon: 21,
    modelName: initialModel,
    taskType: "regression",
    nSplits: 5,
    params: {},
    expertMode: false,
    defaultParams: {},
  });

  const [jobId, setJobId] = useState<string | null>(null);
  const [toggleNuevoEntrenamiento, setToggleNuevoEntrenamiento] =
    useState(false);
  const [showPredictResults, setShowPredictResults] = useState(false);

  // dirty: user has edited hyperparams away from the loaded model defaults
  // JSON.stringify is safe here: both objects share the same key order
  // (both initialized from the same spread of meta.default_params).
  const hyperparamsDirty =
    JSON.stringify(state.params) !== JSON.stringify(state.defaultParams);

  const mode: "predict" | "train" =
    toggleNuevoEntrenamiento || hyperparamsDirty ? "train" : "predict";

  // Reset predict results whenever the user changes the model slot
  useEffect(() => {
    setShowPredictResults(false);
  }, [state.ticker, state.granularity, state.horizon, state.modelName]);

  // KPIs for predict mode — same React Query cache key as ModelPiece, no extra network call
  const safeHorizon = (VALID_HORIZONS as readonly number[]).includes(
    state.horizon
  )
    ? (state.horizon as 1 | 5 | 21)
    : undefined;

  const perfData = useModelsPerformance({
    ticker: state.ticker,
    granularity: state.granularity,
    horizon: safeHorizon,
  });
  const perfItem = perfData.data?.models.find(
    (m) => m.model_name === state.modelName
  );

  const retrainMutation = useRetrainMutation();
  const status = useRetrainStatus(jobId);

  const isTraining =
    !!jobId &&
    status.data?.status !== "done" &&
    status.data?.status !== "error";
  const isDone = status.data?.status === "done";

  function handleTrain() {
    const body: RetrainRequest = {
      ticker: state.ticker,
      model_name: state.modelName,
      granularity: state.granularity,
      horizon: state.horizon,
      task_type: state.taskType,
      n_splits: state.nSplits,
      params: state.expertMode ? state.params : {},
    };
    retrainMutation.mutate(body, {
      onSuccess: (resp) => setJobId(resp.job_id),
    });
  }

  function handlePredict() {
    setShowPredictResults(true);
  }

  return (
    <main className="max-w-screen-2xl mx-auto px-6 lg:px-10 py-10 space-y-12">
      <header className="space-y-2 text-center">
        <h1 className="font-display text-4xl font-bold text-[var(--text-primary)]">
          {t("title")}
        </h1>
        <p className="text-[var(--text-muted)] max-w-2xl mx-auto">
          {mode === "predict" ? t("subtitlePredict") : t("subtitle")}
        </p>
      </header>

      <Pipeline
        state={state}
        onChange={setState}
        onTrain={handleTrain}
        onPredict={handlePredict}
        isTraining={isTraining || retrainMutation.isPending}
        mode={mode}
        toggleNuevoEntrenamiento={toggleNuevoEntrenamiento}
        onToggleNuevoEntrenamiento={setToggleNuevoEntrenamiento}
        hyperparamsDirty={hyperparamsDirty}
      />

      {/* TRAIN mode — existing flow, completely untouched */}
      {mode === "train" && (isTraining || retrainMutation.isPending) && (
        <TrainProgress
          status={status.data ?? null}
          isPending={retrainMutation.isPending}
          isError={
            retrainMutation.isError || status.data?.status === "error"
          }
          errorMsg={
            (retrainMutation.error as Error | null)?.message ??
            status.data?.error ??
            null
          }
        />
      )}

      {mode === "train" && isDone && status.data && (
        <PredictionResults state={state} status={status.data} />
      )}

      {/* TRAIN mode — error al mutar (ej. 503 con training deshabilitado) */}
      {mode === "train" && retrainMutation.isError && !isTraining && !retrainMutation.isPending && (
        <div
          className="rounded-lg border px-6 py-8 text-center space-y-2"
          style={{ borderColor: "var(--border)", background: "var(--bg-card)" }}
        >
          <p className="font-display font-semibold text-[var(--text-primary)]">
            {tProgress("unavailableTitle")}
          </p>
          <p className="text-sm text-[var(--text-muted)] max-w-md mx-auto">
            {tProgress("unavailableMsg")}
          </p>
        </div>
      )}

      {/* PREDICT mode — instant results from deployed .pkl */}
      {mode === "predict" && showPredictResults && (
        <PredictResults state={state} perfItem={perfItem} />
      )}
    </main>
  );
}
