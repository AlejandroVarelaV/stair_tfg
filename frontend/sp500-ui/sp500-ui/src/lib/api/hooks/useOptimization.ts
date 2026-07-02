/**
 * Hooks for the Optuna optimization endpoints (Fase 3, Prompt D).
 *
 * useOptimization   — polls GET /optimize/{jobId}/status every 3s while active.
 * useLaunchOptimization — mutation for POST /optimize.
 * useCancelOptimization — mutation for DELETE /optimize/{jobId}.
 */

import { useMutation, useQuery, useQueryClient } from "@tanstack/react-query";
import { apiDelete, apiPost, apiGet } from "../client";
import type {
  LaunchOptimizationRequest,
  LaunchOptimizationResponse,
  OptimizationStatus,
  OptimizationStatusResponse,
  StudyTrialsResponse,
  StudyBestParamsResponse,
  StudyDeleteResponse,
} from "../types";

const ACTIVE_STATUSES: OptimizationStatus[] = ["pending", "running"];

/** Poll the optimization job status every 3 s while pending/running, stop otherwise. */
export function useOptimization(jobId: string | null) {
  return useQuery({
    queryKey: ["optimization-status", jobId],
    queryFn: () =>
      apiGet<OptimizationStatusResponse>(
        `/api/v1/models/optimize/${jobId}/status`
      ),
    enabled: !!jobId,
    refetchInterval: (query) => {
      const status = query.state.data?.status as OptimizationStatus | undefined;
      if (!status) return 3_000;
      return ACTIVE_STATUSES.includes(status) ? 3_000 : false;
    },
    // Keep stale data visible between polls so progress doesn't flicker
    staleTime: 2_000,
  });
}

/** POST /optimize — launch a new optimization job. */
export function useLaunchOptimization() {
  const queryClient = useQueryClient();

  return useMutation({
    mutationFn: (body: LaunchOptimizationRequest) =>
      apiPost<LaunchOptimizationResponse>("/api/v1/models/optimize", body),
    onSuccess: (data) => {
      // Pre-populate the status query with the initial pending state
      queryClient.setQueryData(["optimization-status", data.job_id], {
        job_id:                  data.job_id,
        status:                  "pending" as OptimizationStatus,
        n_trials_done:           0,
        n_trials_total:          null,
        n_trials_study_at_start: 0,
        n_trials_this_session:   0,
        best_sharpe:             null,
        estimated_remaining_sec: null,
        started_at:              new Date().toISOString(),
        elapsed_sec:             0,
        error_message:           null,
      } satisfies OptimizationStatusResponse);
    },
  });
}

/** DELETE /optimize/{jobId} — request cooperative cancellation. */
export function useCancelOptimization(jobId: string | null) {
  const queryClient = useQueryClient();

  return useMutation({
    mutationFn: () => {
      if (!jobId) throw new Error("No jobId");
      return apiDelete<{ job_id: string; message: string }>(
        `/api/v1/models/optimize/${jobId}`
      );
    },
    onSuccess: () => {
      queryClient.setQueryData(
        ["optimization-status", jobId],
        (prev: OptimizationStatusResponse | undefined) =>
          prev ? { ...prev, status: "cancelled" as OptimizationStatus } : prev
      );
    },
  });
}

// ── Study endpoints (D.1) ────────────────────────────────────────────────── //

interface StudyParams {
  modelName:   string;
  granularity: string;
  horizon:     number;
  taskType:    string;
}

function studyQS(p: StudyParams) {
  return new URLSearchParams({
    model_name:  p.modelName,
    granularity: p.granularity,
    horizon:     String(p.horizon),
    task_type:   p.taskType,
  }).toString();
}

/** GET /optimize/study/trials — trial history for convergence chart.
 *  Refetches every 30 s while hasActiveJob=true (live chart during run). */
export function useStudyTrials(params: StudyParams & { enabled?: boolean; hasActiveJob?: boolean }) {
  const { enabled = true, hasActiveJob = false, ...p } = params;
  return useQuery({
    queryKey: ["study-trials", p.modelName, p.granularity, p.horizon, p.taskType],
    queryFn:  () => apiGet<StudyTrialsResponse>(`/api/v1/models/optimize/study/trials?${studyQS(p)}`),
    enabled,
    staleTime:      hasActiveJob ? 0 : 60_000,
    refetchInterval: hasActiveJob ? 30_000 : false,
    retry: false,
  });
}

/** GET /optimize/study/best_params — best hyperparams from completed study. */
export function useStudyBestParams(params: StudyParams & { enabled?: boolean }) {
  const { enabled = true, ...p } = params;
  return useQuery({
    queryKey: ["study-best-params", p.modelName, p.granularity, p.horizon, p.taskType],
    queryFn:  () => apiGet<StudyBestParamsResponse>(`/api/v1/models/optimize/study/best_params?${studyQS(p)}`),
    enabled,
    staleTime: 60_000,
    retry: false,
  });
}

/** DELETE /optimize/study — destroy entire study (start from scratch). */
export function useDeleteStudy(params: StudyParams) {
  const queryClient = useQueryClient();
  return useMutation({
    mutationFn: () =>
      apiDelete<StudyDeleteResponse>(`/api/v1/models/optimize/study?${studyQS(params)}`),
    onSuccess: () => {
      queryClient.invalidateQueries({ queryKey: ["study-trials",      params.modelName, params.granularity, params.horizon, params.taskType] });
      queryClient.invalidateQueries({ queryKey: ["study-best-params", params.modelName, params.granularity, params.horizon, params.taskType] });
    },
  });
}
