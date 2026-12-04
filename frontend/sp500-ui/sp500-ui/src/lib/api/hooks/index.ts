import { useQuery, useMutation } from "@tanstack/react-query";
import { useState, useCallback } from "react";
import { useLocale } from "next-intl";
import { apiGet, apiPost } from "../client";
import type {
  PricesResponse,
  SentimentResponse,
  StatisticalTestsResponse,
  FeaturesResponse,
  ModelListResponse,
  ModelPerformanceResponse,
  PredictionRow,
  BacktestResult,
  BacktestRequest,
  BacktestResponse,
  RetrainJob,
  NewsItem,
  DailyBriefing,
  RetrainRequest,
  RetrainJobResponse,
  RetrainStatusResponse,
  RetrainCancelResponse,
  ForwardPredictionResponse,
  PredictionHistoryResponse,
  PerformanceByPeriodResponse,
  FeatureImportanceResponse,
  ConstituentsResponse,
  BacktestAnalysisRequest,
  BacktestAnalysisResponse,
} from "../types";

const FIVE_MIN = 5 * 60 * 1000;

// ─── Data ─────────────────────────────────────────────────────────────────────

export function usePrices(params: {
  ticker?: string;
  start: string;
  end: string;
  granularity?: "daily" | "weekly" | "monthly";
}) {
  const { ticker = "SPY", start, end, granularity = "daily" } = params;
  const search = new URLSearchParams({ ticker, start, end, granularity });

  return useQuery({
    queryKey: ["prices", ticker, start, end, granularity],
    queryFn: () =>
      apiGet<PricesResponse>(`/api/v1/data/prices?${search.toString()}`),
    refetchInterval: FIVE_MIN,
  });
}

export function useSentiment(params: {
  ticker?: string;
  start: string;
  end: string;
}) {
  const { ticker = "SPY", start, end } = params;
  const search = new URLSearchParams({ ticker, start, end });

  return useQuery({
    queryKey: ["sentiment", ticker, start, end],
    queryFn: () =>
      apiGet<SentimentResponse>(`/api/v1/data/sentiment?${search.toString()}`),
    refetchInterval: FIVE_MIN,
  });
}

export function useStats(
  params: {
    ticker?: string;
    column?: string;
    start?: string;
    end?: string;
  } = {}
) {
  const { ticker = "SPY", column = "log_return", start, end } = params;

  const search = new URLSearchParams({ ticker, column });
  if (start) search.set("start", start);
  if (end) search.set("end", end);

  return useQuery({
    queryKey: ["stats", ticker, column, start, end],
    queryFn: () =>
      apiGet<StatisticalTestsResponse>(`/api/v1/data/stats?${search.toString()}`),
    refetchInterval: FIVE_MIN,
  });
}

export function useFeatures(params: { ticker?: string; start: string; end: string }) {
  const { ticker = "SPY", start, end } = params;

  const search = new URLSearchParams({ ticker, start, end });

  return useQuery({
    queryKey: ["features", ticker, start, end],
    queryFn: () =>
      apiGet<FeaturesResponse>(`/api/v1/data/features?${search.toString()}`),
    refetchInterval: FIVE_MIN,
  });
}

// ─── Models ───────────────────────────────────────────────────────────────────

export function useModelsList() {
  return useQuery({
    queryKey: ["models", "list"],
    queryFn: () => apiGet<ModelListResponse>("/api/v1/models/list"),
    refetchInterval: FIVE_MIN,
  });
}

export function useModelsPerformance(
  params: {
    ticker?: string;
    granularity?: "daily" | "weekly" | "monthly";
    horizon?: 1 | 5 | 21;
  } = {}
) {
  const { ticker = "SPY", granularity = "daily", horizon = 1 } = params;
  const search = new URLSearchParams({
    ticker,
    granularity,
    horizon: String(horizon),
  });

  return useQuery({
    queryKey: ["models", "performance", ticker, granularity, horizon],
    queryFn: () =>
      apiGet<ModelPerformanceResponse>(`/api/v1/models/performance?${search.toString()}`),
    staleTime: 60_000,
    refetchInterval: FIVE_MIN,
  });
}

export function useRetrainModel() {
  return useMutation({
    mutationFn: (body: { model_id: string; [k: string]: unknown }) =>
      apiPost<RetrainJob>("/api/v1/models/retrain", body),
  });
}

export function useRetrainJob(jobId: string | null) {
  return useQuery({
    queryKey: ["retrain-job", jobId],
    queryFn: () => apiGet<RetrainJob>(`/api/v1/models/retrain/${jobId}`),
    enabled: !!jobId,
    refetchInterval: (query) => {
      const status = query.state.data?.status;
      if (status === "completed" || status === "failed") return false;
      return 2_000;
    },
  });
}

// ─── Predictions ──────────────────────────────────────────────────────────────

export function usePredictionsLatest() {
  return useQuery({
    queryKey: ["predictions", "latest"],
    queryFn: () => apiGet<PredictionRow[]>("/api/v1/predictions/latest"),
  });
}

export function usePredictionsHistory(modelId?: string) {
  return useQuery({
    queryKey: ["predictions", "history", modelId],
    queryFn: () =>
      apiGet<PredictionRow[]>(
        `/api/v1/predictions/history${modelId ? `?model_id=${modelId}` : ""}`
      ),
  });
}

export function usePredictionsForward(steps?: number) {
  return useQuery({
    queryKey: ["predictions", "forward", steps],
    queryFn: () =>
      apiGet<PredictionRow[]>(
        `/api/v1/predictions/forward${steps ? `?steps=${steps}` : ""}`
      ),
    enabled: steps !== undefined,
  });
}

// ─── Backtest ─────────────────────────────────────────────────────────────────

export function useBacktestRun() {
  const [isLoading, setIsLoading] = useState(false);
  // Error crudo (típicamente ApiError), no un string ya formateado: el
  // caller necesita status/detail para distinguir 401/403/429 de un fallo
  // genérico (ver isUnauthorized/isEmailNotVerified/getRateLimitInfo en
  // BacktestPanel), igual que expone useMutation().error en el resto de la app.
  const [error, setError] = useState<unknown>(null);

  const run = useCallback(async (params: BacktestRequest): Promise<BacktestResponse> => {
    setIsLoading(true);
    setError(null);
    try {
      return await apiPost<BacktestResponse>("/api/v1/backtest/run", params);
    } catch (e) {
      setError(e);
      throw e;
    } finally {
      setIsLoading(false);
    }
  }, []);

  return { run, isLoading, error };
}

// ─── News & Briefing ──────────────────────────────────────────────────────────

export function useNews(ticker = "SPY", limit = 8) {
  return useQuery({
    queryKey: ["news", ticker, limit],
    queryFn: () =>
      apiGet<NewsItem[]>(`/api/v1/data/news?ticker=${ticker}&limit=${limit}`),
    refetchInterval: FIVE_MIN,
    retry: 0,
  });
}

export function useBriefing(ticker = "SPY") {
  const locale = useLocale();
  return useQuery({
    queryKey: ["briefing", ticker, locale],
    queryFn: () =>
      apiGet<DailyBriefing>(`/api/v1/data/briefing?ticker=${ticker}&locale=${locale}`),
    refetchInterval: FIVE_MIN,
    retry: 0,
  });
}

// ─── Retrain (Fase 5) ─────────────────────────────────────────────────────────

export function useRetrainMutation() {
  return useMutation({
    mutationFn: (body: RetrainRequest) =>
      apiPost<RetrainJobResponse>("/api/v1/models/retrain", body),
  });
}

export function useRetrainStatus(
  jobId: string | null,
  options?: { pollInterval?: number }
) {
  const interval = options?.pollInterval ?? 1500;
  return useQuery({
    queryKey: ["retrain-status", jobId],
    queryFn: () =>
      apiGet<RetrainStatusResponse>(`/api/v1/models/retrain/${jobId}`),
    enabled: !!jobId,
    refetchInterval: (query) => {
      const data = query.state.data as RetrainStatusResponse | undefined;
      if (!data) return interval;
      if (
        data.status === "done" ||
        data.status === "failed" ||
        data.status === "cancelled"
      )
        return false;
      return interval;
    },
  });
}

/**
 * POST /retrain/{job_id}/cancel. NO confirma cancelación instantánea (ver
 * RetrainCancelResponse) — el estado terminal real se sigue viendo por el
 * polling de useRetrainStatus, no por la respuesta de esta mutación.
 */
export function useCancelRetrain() {
  return useMutation({
    mutationFn: (jobId: string) =>
      apiPost<RetrainCancelResponse>(
        `/api/v1/models/retrain/${jobId}/cancel`,
        {}
      ),
  });
}

// ─── Predictions (Fase 5) ─────────────────────────────────────────────────────

export function useForwardPrediction(params: {
  ticker?: string;
  model_name?: string;
  granularity?: string;
  horizon?: number;
  n_steps?: number;
  enabled?: boolean;
}) {
  const {
    ticker = "SPY",
    model_name,
    granularity = "daily",
    horizon = 21,
    n_steps = 1,
    enabled = true,
  } = params;

  const search = new URLSearchParams({
    ticker,
    granularity,
    horizon: String(horizon),
    n_steps: String(n_steps),
  });
  if (model_name) search.set("model_name", model_name);

  return useQuery({
    queryKey: [
      "predictions-forward",
      ticker,
      model_name,
      granularity,
      horizon,
      n_steps,
    ],
    queryFn: () =>
      apiGet<ForwardPredictionResponse>(
        `/api/v1/predictions/forward?${search.toString()}`
      ),
    enabled,
    staleTime: 30 * 1000,
  });
}

export function usePerformanceByPeriod(params: {
  ticker?: string;
  granularity?: "daily" | "weekly" | "monthly";
  horizon?: 1 | 5 | 21;
}) {
  const ticker      = params.ticker      ?? "SPY";
  const granularity = params.granularity ?? "daily";
  const horizon     = params.horizon     ?? 1;

  return useQuery({
    queryKey: ["models", "performance", "by-period", ticker, granularity, horizon],
    queryFn: () =>
      apiGet<PerformanceByPeriodResponse>(
        `/api/v1/models/performance/by-period?ticker=${ticker}&granularity=${granularity}&horizon=${horizon}`
      ),
    staleTime: 60_000,
  });
}

const SHAP_MODELS = new Set([
  "random_forest",
  "xgboost",
  "random_forest_clf",
  "xgboost_clf",
]);

const LINEAR_MODELS_SET      = new Set(["ridge", "lasso"]);
const PERMUTATION_MODELS_SET = new Set(["lstm", "gru"]);
const NO_FEATURE_MODELS_SET  = new Set(["baseline_mean"]);

// stacking_clf is NOT in EXPLAINABLE_MODELS — the component shows an honest
// EmptyState citing Wolpert (1992) instead of querying the API.
const EXPLAINABLE_MODELS = new Set([
  ...SHAP_MODELS,
  ...LINEAR_MODELS_SET,
  ...PERMUTATION_MODELS_SET,
  ...NO_FEATURE_MODELS_SET,
]);

export function supportsExplainability(modelName: string): boolean {
  return EXPLAINABLE_MODELS.has(modelName);
}

export function getExplainabilityMethod(
  modelName: string,
):
  | "shap"
  | "linear_coefficients"
  | "permutation_importance"
  | "no_features"
  | "stacking_unsupported"
  | "unsupported"
{
  if (SHAP_MODELS.has(modelName))             return "shap";
  if (LINEAR_MODELS_SET.has(modelName))       return "linear_coefficients";
  if (PERMUTATION_MODELS_SET.has(modelName))  return "permutation_importance";
  if (NO_FEATURE_MODELS_SET.has(modelName))   return "no_features";
  if (modelName === "stacking_clf")           return "stacking_unsupported";
  return "unsupported";
}

/** @deprecated Usar supportsExplainability + getExplainabilityMethod */
export const isTreeModel = (modelName: string): boolean =>
  SHAP_MODELS.has(modelName);

export function useFeatureImportance(params: {
  modelName: string;
  ticker?: string;
  enabled?: boolean;
}) {
  const { modelName, ticker = "SPY", enabled = true } = params;
  const supports = supportsExplainability(modelName);

  return useQuery({
    queryKey: ["models", "feature-importance", modelName, ticker],
    queryFn: () =>
      apiGet<FeatureImportanceResponse>(
        `/api/v1/models/${modelName}/feature-importance?ticker=${ticker}`
      ),
    staleTime: 60_000,
    enabled: enabled && supports,
    retry: false,
  });
}

export function usePredictionHistory(params: {
  ticker?: string;
  model_name?: string;
  granularity?: string;
  horizon?: number;
  start: string;
  end: string;
  enabled?: boolean;
}) {
  const {
    ticker = "SPY",
    model_name = "xgboost",
    granularity = "daily",
    horizon = 1,
    start,
    end,
    enabled = true,
  } = params;

  const search = new URLSearchParams({
    ticker,
    model_name,
    granularity,
    horizon: String(horizon),
    start,
    end,
  });

  return useQuery({
    queryKey: [
      "predictions-history",
      ticker,
      model_name,
      granularity,
      horizon,
      start,
      end,
    ],
    queryFn: () =>
      apiGet<PredictionHistoryResponse>(
        `/api/v1/predictions/history?${search.toString()}`
      ),
    enabled,
  });
}

export function useConstituents(params: {
  ticker?: string;
  top_n?: number;
}) {
  const { ticker = "SPY", top_n = 10 } = params;
  const search = new URLSearchParams({ ticker, top_n: String(top_n) });

  return useQuery({
    queryKey: ["constituents", ticker, top_n],
    queryFn: () =>
      apiGet<ConstituentsResponse>(
        `/api/v1/data/constituents?${search.toString()}`
      ),
    staleTime: 5 * 60 * 1000,
  });
}

// ─── AI Analysis ──────────────────────────────────────────────────────────────

/**
 * Sends backtest metrics to the Groq-powered analysis endpoint and returns
 * a natural-language summary.  Plain async function — call it imperatively
 * (no useQuery wrapper needed; the component manages its own loading state).
 */
export async function analyzeBacktest(
  req: BacktestAnalysisRequest
): Promise<BacktestAnalysisResponse> {
  return apiPost<BacktestAnalysisResponse>("/api/v1/analysis/backtest-summary", req);
}
