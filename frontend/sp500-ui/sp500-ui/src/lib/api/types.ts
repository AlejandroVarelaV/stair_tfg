// ─── Data: prices ────────────────────────────────────────────────────────────

export interface PriceBar {
  date: string;
  open: number;
  high: number;
  low: number;
  close: number;
  adj_close: number;
  volume: number;
  log_return: number;
}

export interface PricesResponse {
  ticker: string;
  granularity: string;
  start: string;
  end: string;
  n_bars: number;
  bars: PriceBar[];
}

export type PriceRow = PriceBar;

// ─── Data: sentiment ─────────────────────────────────────────────────────────

export interface SentimentPoint {
  date: string;
  vix_close: number;
  vix_sentiment: string;
  vix_sentiment_score: number;
  news_sentiment_score: number;
}

export interface SentimentResponse {
  ticker: string;
  start: string;
  end: string;
  n_rows: number;
  series: SentimentPoint[];
}

export type SentimentRow = SentimentPoint;

export interface StatsResult {
  ticker: string;
  adf_statistic: number;
  adf_pvalue: number;
  kpss_statistic: number;
  kpss_pvalue: number;
  jb_statistic: number;
  jb_pvalue: number;
  is_stationary: boolean;
  is_normal: boolean;
  // TODO: confirmar schema — puede incluir período de análisis
}

// ─── Models endpoints ──────────────────────────────────────────────────────────

/** @deprecated Fase 0 stub — reemplazado por ModelInfo real en Fase 4 */
export interface ModelInfoDeprecated {
  id: string;
  name: string;
  type: string;
  horizon: number;
  trained_at?: string;
  metrics?: ModelMetricsDeprecated;
}

/** @deprecated Fase 0 stub */
export interface ModelMetricsDeprecated {
  rmse: number;
  mae: number;
  mape: number;
  r2: number;
}

// ─── Models: list ─────────────────────────────────────────────────────────────

export interface ModelInfo {
  name: string;
  task_type: string;
  requires_sequences: boolean;
  class_name: string;
  default_params: Record<string, unknown>;
}

export interface ModelListResponse {
  total: number;
  models: ModelInfo[];
}

export interface ModelOosMetrics {
  directional_accuracy: number;
  sharpe_ratio_oos?: number | null;
  // Regression (absent for classifiers)
  mae?: number | null;
  rmse?: number | null;
  r2?: number | null;
  // Classification (absent for regressors)
  roc_auc?: number | null;
  mcc?: number | null;
  brier_score?: number | null;
  f1?: number | null;
  accuracy?: number | null;
  precision?: number | null;
  recall?: number | null;
  brier_score_raw?: number | null;
  brier_score_calibrated?: number | null;
}

// ─── Optimization (Fase 3, Prompt D) ─────────────────────────────────────────

export type OptimizationStatus =
  | "pending"
  | "running"
  | "done"
  | "failed"
  | "timeout"
  | "cancelled";

export interface OptimizationStatusResponse {
  job_id:                  string;
  status:                  OptimizationStatus;
  n_trials_done:           number;
  n_trials_total:          number | null;
  n_trials_study_at_start: number;
  n_trials_this_session:   number;
  best_sharpe:             number | null;
  estimated_remaining_sec: number | null;
  started_at:              string;
  elapsed_sec:             number | null;
  error_message:           string | null;
}

export interface LaunchOptimizationRequest {
  model_name:  string;
  granularity: string;
  horizon:     number;
  task_type:   string;
  n_trials?:   number;
}

export interface LaunchOptimizationResponse {
  job_id:   string;
  status:   OptimizationStatus;
  message:  string;
}

// ── Study endpoints (D.1) ─────────────────────────────────────────────────────

export interface StudyTrialItem {
  number:      number;
  value:       number | null;
  state:       string;
  best_so_far: number | null;
}

export interface StudyTrialsResponse {
  study_name: string;
  n_trials:   number;
  best_value: number | null;
  trials:     StudyTrialItem[];
}

export interface StudyBestParamsResponse {
  study_name:  string;
  params:      Record<string, number | string | boolean | null>;
  best_value:  number;
  n_trials:    number;
}

export interface StudyDeleteResponse {
  deleted:          boolean;
  study_name:       string;
  n_trials_removed: number;
}

export interface ModelPerformanceItem {
  model_name: string;
  task_type: string;
  directional_acc: number;
  oos_metrics: ModelOosMetrics;
  trained_at: string;
  n_train_samples: number;
  run_tag?: string | null;
  is_deployed?: boolean | null;
  is_degenerate?: boolean | null;
  low_signal?: boolean | null;
  is_calibrated?: boolean | null;
}

export interface ModelPerformanceResponse {
  ticker: string;
  granularity: string;
  horizon: number;
  n_models: number;
  models: ModelPerformanceItem[];
  best_model: string | null;
}

// ─── Predictions endpoints ────────────────────────────────────────────────────

export interface PredictionRow {
  date: string;
  predicted: number;
  actual?: number;        // null para predicciones futuras
  lower_bound?: number;
  upper_bound?: number;
  model_id: string;
}

// ─── Backtest endpoints ───────────────────────────────────────────────────────

export type StrategyName = "buy_and_hold" | "mean_reversion" | "model_signal";
export type SizingMethod = "full" | "fraction" | "kelly";
export type TaxRegime = "irpf_individual" | "is_pyme" | "is_general";
export type ContributionFrequency =
  | "monthly"
  | "quarterly"
  | "four_monthly"
  | "biannual"
  | "annual"
  | "none";

export interface ContributionTranche {
  amount: number;                        // positive = contribution, negative = withdrawal
  frequency: ContributionFrequency;
  start_date?: string | null;            // ISO date, mutually exclusive with start_contribution_n
  start_contribution_n?: number | null;  // 1-based index into contribution count
}

export interface PeriodicContributions {
  tranches: ContributionTranche[];       // max 5
}

/** An event emitted by the engine for each actual contribution / withdrawal. */
export interface ContributionEvent {
  date: string;    // ISO date "YYYY-MM-DD"
  amount: number;  // signed EUR; positive = contribution, negative = withdrawal
  price: number;   // price of the asset at that date
}

export interface BacktestRequest {
  ticker?: string;
  start_date: string;
  end_date: string;
  strategy_name: StrategyName;
  model_name?: string;
  horizon?: number;
  granularity?: string;
  initial_capital?: number;
  /** @deprecated Use commission_bps + slippage_bps instead */
  transaction_cost?: number;
  commission_bps?: number;
  slippage_bps?: number;
  broker_preset?: string;
  buy_threshold?: number;
  sell_threshold?: number;
  sizing_method?: SizingMethod;
  tax_regime?: TaxRegime;
  allow_short?: boolean;
  periodic_contributions?: PeriodicContributions | null;
}

export interface CostsBreakdown {
  commission_total_eur: number;
  slippage_total_eur: number;
  total_eur: number;
  as_pct_of_capital: number;
  commission_bps_used: number;
  slippage_bps_used: number;
  broker_preset: string | null;
}

export interface BrokerPreset {
  label: string;
  commission_bps: number;
  slippage_bps: number;
  url: string;
  verified_on: string;
  notes: string;
  url_note?: string;
}

export interface BrokerPresetsResponse {
  presets: Record<string, BrokerPreset>;
  default: {
    label: string;
    commission_bps: number;
    slippage_bps: number;
    total_bps: number;
    description: string;
  };
  min_slippage_bps: number;
  slippage_tooltip: string;
}

export interface EquityPoint {
  date: string;
  portfolio_value: number;
  benchmark_value: number;
  signal: number;
  equity: number;
}

export interface TaxBracket {
  bracket: string;
  rate: number;
  base: number;
  tax: number;
}

export interface BacktestMetrics {
  total_return: number;
  annualized_return: number;
  sharpe_ratio: number;
  max_drawdown: number;
  win_rate: number;
  n_trades: number;
  final_capital: number;
  /** null cuando el benchmark B&H no pudo calcularse (ver alpha). */
  benchmark_return: number | null;
  /** null cuando benchmark_return es null — no hay base para compararse. */
  alpha: number | null;
}

export interface BacktestResponse {
  /**
   * Primera y última fecha REALMENTE simuladas (primer/último paso del motor,
   * BacktestResult.period_start/period_end), no las pedidas: si no hay datos
   * al principio del rango pedido, start_date es posterior a la fecha pedida.
   */
  start_date: string;
  end_date: string;
  equity_curve: EquityPoint[];
  metrics: BacktestMetrics;
  tax_regime: string;
  tax_due_eur: number;
  net_gain_before_tax: number;
  net_gain_after_tax: number;
  effective_tax_rate: number;
  tax_breakdown: TaxBracket[];
  n_trades: number;
  n_points: number;
  gross_gain_eur: number;
  gross_loss_eur: number;
  ttwrr: number | null;
  /** Total amount contributed (injected) during the backtest, in EUR. */
  total_contributed_eur?: number;
  /** Total amount withdrawn during the backtest, in EUR (positive value). */
  total_withdrawn_eur?: number;
  /** Tax impact specifically from withdrawal gains, in EUR. */
  tax_impact_from_withdrawals_eur?: number;
  /** Per-event log of each contribution / withdrawal that occurred. */
  contribution_events?: ContributionEvent[] | null;
  /**
   * Time-Weighted Return: measures manager performance independently of the
   * timing of contributions. Present only when there were cash-flow events.
   */
  twr?: number | null;
  /**
   * Money-Weighted Return (IRR, annualised): reflects the investor's actual
   * return weighted by the capital invested at each point in time.
   * Present only when there were cash-flow events.
   */
  mwr?: number | null;
  costs_breakdown?: CostsBreakdown | null;
  /**
   * Timestamp ISO 8601 del último entrenamiento del modelo usado en
   * strategy_name="model_signal". Ausente/null si el backend aún no lo
   * expone o la estrategia no usa un modelo — el aviso "dentro de muestra"
   * cae entonces a un texto genérico (ver BacktestPanel).
   */
  model_trained_at?: string | null;
  /**
   * Solo presente en el resultado de ejemplo precalculado que se sirve a
   * anónimos desde /demo/backtest_demo.json — nunca lo emite el backend.
   */
  is_demo?: boolean;
}

// ─── AI Analysis ─────────────────────────────────────────────────────────────

export interface BacktestAnalysisRequest {
  locale?: string;           // "es" | "en" | "gl"
  strategy_name: string;
  model_name?: string | null;
  horizon?: number | null;
  initial_capital: number;
  start_date: string;
  end_date: string;
  tax_regime: string;
  cagr: number;
  sharpe: number;
  max_drawdown: number;
  total_return: number;
  n_trades: number;
  benchmark_cagr?: number | null;
  benchmark_sharpe?: number | null;
  benchmark_total_return?: number | null;
  twr?: number | null;
  mwr?: number | null;
  total_contributed?: number | null;
  total_withdrawn?: number | null;
  tax_impact_from_withdrawals?: number | null;
}

export interface BacktestAnalysisResponse {
  summary: string;
  model_used: string;
  locale: string;
}

/** @deprecated Use BacktestResponse */
export interface BacktestResult {
  strategy: string;
  total_return: number;
  annualized_return: number;
  sharpe_ratio: number;
  max_drawdown: number;
  win_rate: number;
  equity_curve: EquityPoint[];
}

export interface Trade {
  entry_date: string;
  exit_date: string;
  entry_price: number;
  exit_price: number;
  return: number;
  side: "long" | "short";
}

// ─── News & Briefing ──────────────────────────────────────────────────────────

export interface NewsItem {
  id: string;
  ticker: string;
  headline: string;
  source: string;
  url: string;
  published_at: string;            // ISO 8601
  sentiment_score: number;         // -1..1
  sentiment_label: "positive" | "neutral" | "negative";
}

export interface DailyBriefing {
  ticker: string;
  generated_at: string;
  sentiment_summary: "positive" | "neutral" | "negative";
  text: string;
  highlights?: string[];
}

// ─── Stats ────────────────────────────────────────────────────────────────────

export interface DescriptiveStats {
  mean: number;
  std: number;
  skewness: number;
  kurtosis_excess: number;
  min: number;
  max: number;
}

export interface ADFResult {
  statistic: number;
  p_value: number;
  is_stationary: boolean;
  interpretation: string;
}

export interface KPSSResult {
  statistic: number;
  p_value: number;
  is_stationary: boolean;
  interpretation: string;
}

export interface JarqueBeraResult {
  statistic: number;
  p_value: number;
  is_normal: boolean;
  interpretation: string;
}

export interface OutliersResult {
  method: string;
  n_outliers: number;
  pct_outliers: number;
  dates: string[];
  values: number[];
}

export interface StatisticalTestsResponse {
  ticker: string;
  column: string;
  start: string | null;
  end: string | null;
  series_name: string;
  n_observations: number;
  descriptive: DescriptiveStats;
  adf: ADFResult;
  kpss: KPSSResult;
  stationarity_conclusion: string;
  jarque_bera: JarqueBeraResult;
  outliers: OutliersResult;
}

// ─── Features ─────────────────────────────────────────────────────────────────

export interface FeatureRow {
  date: string;
  // Volatilidad rolling
  vol_5d: number | null;
  vol_10d: number | null;
  vol_21d: number | null;
  vol_63d: number | null;
  vol_126d: number | null;
  vol_252d: number | null;
  // Momentum rolling
  momentum_5d: number | null;
  momentum_10d: number | null;
  momentum_21d: number | null;
  momentum_63d: number | null;
  momentum_126d: number | null;
  momentum_252d: number | null;
  // Momentum técnico (calendario)
  mom_1m: number | null;
  mom_3m: number | null;
  mom_6m: number | null;
  mom_12m: number | null;
  mom_accel: number | null;
  // Tendencia y osciladores
  macd_histogram: number | null;
  rsi_14: number | null;
  is_bull_regime: number | null;
  dist_sma50: number | null;
  dist_sma200: number | null;
  dist_to_rolling_high: number | null;
  rolling_drawdown_3m: number | null;
  bb_position: number | null;
  vol_zscore: number | null;
  vol_ratio_6m: number | null;
  vol_change_21d: number | null;
  // Señales VIX
  vix_level: number | null;
  vix_above_20: number | null;
  vix_above_30: number | null;
  vix_ratio_6m: number | null;
  vix_change_21d: number | null;
  // Macro económico
  yield_spread_10y3m: number | null;
  fed_funds_rate: number | null;
  fed_funds_change_21d: number | null;
  fed_raising_cycle: number | null;
  tlt_return_21d: number | null;
  gld_close_norm: number | null;
  // Estacionales
  is_january: number | null;
  is_december: number | null;
  is_may_to_october: number | null;
  month_of_year: number | null;
  prev_day_was_down: number | null;
}

export interface FeaturesResponse {
  ticker: string;
  start: string;
  end: string;
  n_rows: number;
  features: FeatureRow[];
}

// ─── Job polling (Fase 0 stub) ────────────────────────────────────────────────

/** @deprecated Use RetrainStatusResponse (Fase 5) */
export interface RetrainJob {
  job_id: string;
  status: "pending" | "running" | "completed" | "failed";
  progress?: number;    // 0-100
  model_id?: string;
  error?: string;
}

// ─── Retrain (Fase 5) ─────────────────────────────────────────────────────────

export interface RetrainRequest {
  ticker?: string;
  model_name: string;
  granularity?: string;
  horizon?: number;
  task_type?: string;
  n_splits?: number;
  params?: Record<string, unknown>;
}

export interface RetrainJobResponse {
  job_id: string;
  model_name: string;
  ticker: string;
  granularity: string;
  horizon: number;
  status: "queued";
  message: string;
}

export interface RetrainStatusResponse {
  job_id: string;
  model_name: string;
  ticker: string;
  /**
   * Estado real de la tabla `jobs` (CHECK jobs_status_check en
   * database/migrations/032_jobs.sql), sin colapsar. No incluye 'timeout':
   * ese estado solo existe para optuna_jobs (/optimize), la tabla `jobs`
   * de retrain no lo admite.
   */
  status: "queued" | "running" | "done" | "failed" | "cancelled";
  progress: number | null;
  result: Record<string, unknown> | null;
  /** Mensaje si status='failed'. Puede llevar texto neutro si status='cancelled', pero no lo uses para distinguir estados: usa 'status'. */
  error: string | null;
  started_at: string | null;
  completed_at: string | null;
}

/**
 * 'cancelled' (job en cola, cancelado ya) o 'running' (cancelación
 * solicitada, pendiente de que el worker la recoja en su próximo
 * checkpoint entre folds). NO confirma que el job ya terminó — para eso
 * hay que seguir el polling de RetrainStatusResponse.
 */
export interface RetrainCancelResponse {
  job_id: string;
  status: "cancelled" | "running";
  message: string;
}

// ─── Predictions (Fase 5) ─────────────────────────────────────────────────────

export interface ForwardPredictionStep {
  step: number;
  prediction_date: string;
  target_date: string;
  predicted_return: number;
  directional_signal: "SUBE" | "BAJA";
  confidence: number;
  cumulative_return: number;
}

export interface ForwardPredictionResponse {
  ticker: string;
  model_name: string;
  granularity: string;
  horizon: number;
  n_steps: number;
  generated_at: string;
  warning: string | null;
  steps: ForwardPredictionStep[];
}

export interface PredictionHistoryItem {
  date: string;
  predicted_return: number;
  actual_return?: number | null;
  [k: string]: unknown;
}

export interface PredictionHistoryResponse {
  ticker: string;
  model_name: string;
  granularity: string;
  horizon: number;
  start: string;
  end: string;
  n_points: number;
  series: PredictionHistoryItem[];
}

// ─── Saved models (Fase 5 / Simulación) ──────────────────────────────────────

export interface SavedModelConfig {
  id: string;
  label: string;
  ticker: string;
  model_name: string;
  granularity: string;
  horizon: number;
  n_splits: number;
  params: Record<string, unknown>;
  result: {
    directional_acc: number;
    rmse: number | null;
    mae: number | null;
    trained_at: string;
  } | null;
  saved_at: string;
}

// ─── Feature importance (SHAP) ───────────────────────────────────────────────

export interface ShapFeature {
  feature_name: string;
  mean_abs_shap: number;
  rank: number;
  n_folds: number;
}

export interface FeatureImportanceResponse {
  model_name: string;
  ticker: string;
  method: "shap" | "linear_coefficients" | "permutation_importance" | "no_features";
  n_folds_total: number;
  features: ShapFeature[];
}

// ─── Performance by period ────────────────────────────────────────────────────

export interface PeriodPerformance {
  period_label: string;
  period_type: "annual" | "regime";
  period_start: string;
  period_end: string;
  n_predictions: number;
  directional_accuracy: number | null;
  auc_roc: number | null;
  mae: number | null;
  mean_predicted: number | null;
  mean_actual: number | null;
}

export interface ModelPeriodPerformance {
  model_name: string;
  ticker: string;
  horizon: number;
  periods: PeriodPerformance[];
  n_periods: number;
}

export interface PerformanceByPeriodResponse {
  ticker: string;
  granularity: string;
  horizon: number;
  n_models: number;
  models: ModelPeriodPerformance[];
}

// ─── Constituents (holdings + sentiment) ─────────────────────────────────────

export interface ConstituentSentiment {
  rank:            number;
  symbol:          string;
  name:            string;
  weight:          number;
  sentiment_score: number | null;
  sentiment_label: "positive" | "neutral" | "negative" | "none";
  n_articles:      number;
  last_article_at: string | null;
}

export interface ConstituentsResponse {
  ticker:       string;
  top_n:        number;
  updated_at:   string | null;
  constituents: ConstituentSentiment[];
}
