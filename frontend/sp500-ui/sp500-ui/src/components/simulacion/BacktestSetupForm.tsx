"use client";

import { useState, useMemo, useEffect } from "react";
import { useTranslations, useLocale } from "next-intl";
import { ChevronDown, ChevronUp } from "lucide-react";
import { clsx } from "clsx";
import { Card } from "@/components/common/Card";
import {
  STRATEGIES,
  BACKTEST_MODELS,
  TAX_REGIMES,
  SIZING_METHODS,
  BACKTEST_DEFAULTS,
} from "@/lib/constants/backtest";
import { MARKET_DATA_MIN_DATE } from "@/lib/constants/market-data";
import { todayISO, formatISODateLong } from "@/lib/utils/date-window";
import type { BacktestRequest, StrategyName, SizingMethod, TaxRegime, PeriodicContributions } from "@/lib/api/types";
import { LupaTooltip } from "@/components/common/LupaTooltip";
import { ModelSelector, type ModelPerfInfo } from "@/components/common/ModelSelector";
import { ConfirmDialog } from "@/components/common/ConfirmDialog";
import { useModelsPerformance } from "@/lib/api/hooks";
import { useStudyBestParams } from "@/lib/api/hooks/useOptimization";
import { useAuthStatus } from "@/lib/auth/useAuthStatus";
import { validHorizons } from "@/lib/utils/valid-horizons";

const OPTUNA_SIMULACION_MODELS = new Set(["xgboost", "xgboost_clf", "random_forest", "random_forest_clf"]);

const THRESHOLD_CONFIG = {
  regression:     { min: -0.1, max: 0.1, step: 0.001, buyDefault: 0.001, sellDefault: -0.001 },
  classification: { min: 0,    max: 1,   step: 0.01,  buyDefault: 0.5,   sellDefault: 0.5 },
} as const;

function taskTypeOf(modelName: string): "regression" | "classification" {
  return BACKTEST_MODELS.find((m) => m.name === modelName)?.task_type ?? "regression";
}

import { ContributionsSection } from "./ContributionsSection";
import { BACKTEST_FORM_KEY } from "@/lib/auth/sessionScopedStorage";
import {
  BrokerCostSelector,
  type CostParams,
  MIN_COMMISSION,
  MAX_COMMISSION,
  MIN_SLIPPAGE,
  MAX_SLIPPAGE,
} from "@/components/BrokerCostSelector";

// ─── sessionStorage helpers (safe in SSR / private-mode) ─────────────────────

interface PersistedForm {
  values:        BacktestFormValues;
  contributions: PeriodicContributions | null;
}

function safeGet<T>(key: string): T | null {
  try { return JSON.parse(sessionStorage.getItem(key) ?? "null") as T; }
  catch { return null; }
}
function safeSet(key: string, value: unknown): void {
  try { sessionStorage.setItem(key, JSON.stringify(value)); }
  catch { /* quota exceeded or SSR — ignore */ }
}

// ─────────────────────────────────────────────────────────────────────────────

const GRANULARITY_OPTIONS = ["daily", "weekly", "monthly"] as const;
type Granularity = typeof GRANULARITY_OPTIONS[number];
const HORIZON_OPTIONS = [1, 5, 21] as const;
type BacktestHorizon = typeof HORIZON_OPTIONS[number];

export interface BacktestFormValues {
  strategy_name: StrategyName;
  model_name: string;
  granularity: Granularity;
  horizon: BacktestHorizon;
  start_date: string;
  end_date: string;
  initial_capital: number;
  tax_regime: TaxRegime;
  transaction_cost: number;
  commission_bps: number;
  slippage_bps: number;
  broker_preset: string | null;
  buy_threshold: number;
  sell_threshold: number;
  sizing_method: SizingMethod;
  allow_short: boolean;
}

interface Props {
  onSubmit: (params: BacktestRequest) => void;
  isLoading: boolean;
  /** Called after the form resets to defaults so the parent can clear its result state too. */
  onReset?: () => void;
}

function toBacktestRequest(
  v: BacktestFormValues,
  contributions: PeriodicContributions | null,
): BacktestRequest {
  return {
    ticker:                  BACKTEST_DEFAULTS.ticker,
    granularity:             v.granularity,
    horizon:                 v.horizon,
    start_date:              v.start_date,
    end_date:                v.end_date,
    strategy_name:           v.strategy_name,
    model_name:              v.strategy_name === "model_signal" ? v.model_name : undefined,
    initial_capital:         v.initial_capital,
    tax_regime:              v.tax_regime,
    transaction_cost:        v.transaction_cost,
    commission_bps:          v.commission_bps,
    slippage_bps:            v.slippage_bps,
    broker_preset:           v.broker_preset ?? undefined,
    buy_threshold:           v.buy_threshold,
    sell_threshold:          v.sell_threshold,
    sizing_method:           v.sizing_method,
    allow_short:             v.allow_short,
    periodic_contributions:  contributions ?? undefined,
  };
}

export function BacktestSetupForm({ onSubmit, isLoading, onReset }: Props) {
  const t  = useTranslations("simulacion.form");
  const tT = useTranslations("simulacion.tooltips");
  const tFamilies = useTranslations("modelos.families");
  const locale = useLocale();
  const today = todayISO();

  const _defaults: BacktestFormValues = {
    strategy_name:    "buy_and_hold",
    model_name:       "xgboost",
    granularity:      "daily",
    horizon:          1,
    start_date:       "",
    end_date:         "",
    initial_capital:  BACKTEST_DEFAULTS.initial_capital,
    tax_regime:       BACKTEST_DEFAULTS.tax_regime,
    transaction_cost: BACKTEST_DEFAULTS.transaction_cost,
    commission_bps:   5.0,
    slippage_bps:     2.0,
    broker_preset:    null,
    buy_threshold:    BACKTEST_DEFAULTS.buy_threshold,
    sell_threshold:   BACKTEST_DEFAULTS.sell_threshold,
    sizing_method:    BACKTEST_DEFAULTS.sizing_method,
    allow_short:      BACKTEST_DEFAULTS.allow_short,
  };

  // Restore form values from sessionStorage so they survive locale/theme changes.
  const [values, setValues] = useState<BacktestFormValues>(
    () => safeGet<PersistedForm>(BACKTEST_FORM_KEY)?.values ?? _defaults,
  );

  const [advancedOpen, setAdvancedOpen] = useState(false);
  const [contributions, setContributions] = useState<PeriodicContributions | null>(
    () => safeGet<PersistedForm>(BACKTEST_FORM_KEY)?.contributions ?? null,
  );

  // Persist form state every time values or contributions change.
  useEffect(() => {
    safeSet(BACKTEST_FORM_KEY, { values, contributions } satisfies PersistedForm);
  }, [values, contributions]);
  const [validationError, setValidationError] = useState<string | null>(null);
  const [showResetConfirm, setShowResetConfirm] = useState(false);

  // Naipe pattern: pre-fetch all 3 horizons for the selected granularity so
  // granularity switches are instant (cache warm, no cold-cache flicker).
  // The only combo demonstrably producing persistent empty labels was monthly+h=21
  // (0 deployed models → API returns {models:[]}). The weekly symptom was never
  // reproduced. After the validHorizons poda, no selectable combo can reach h=21
  // on monthly, making the question moot.
  const { data: perfH1  } = useModelsPerformance({ ticker: "SPY", granularity: values.granularity, horizon: 1  });
  const { data: perfH5  } = useModelsPerformance({ ticker: "SPY", granularity: values.granularity, horizon: 5  });
  const { data: perfH21 } = useModelsPerformance({ ticker: "SPY", granularity: values.granularity, horizon: 21 });

  const perfData = values.horizon === 1 ? perfH1 : values.horizon === 5 ? perfH5 : perfH21;

  const perfMap = useMemo(() => {
    const map = new Map<string, ModelPerfInfo>();
    if (!perfData?.models) return map;
    for (const item of perfData.models) {
      const s = item.oos_metrics?.sharpe_ratio_oos;
      map.set(item.model_name, {
        sharpeLabel:  s != null ? `Sharpe ${s.toFixed(2)}` : undefined,
        isDegenerate: item.is_degenerate === true,
        lowSignal:    item.low_signal === true,
      });
    }
    return map;
  }, [perfData]);

  function patch<K extends keyof BacktestFormValues>(key: K, value: BacktestFormValues[K]) {
    setValues((prev) => ({ ...prev, [key]: value }));
  }

  function handleSubmit(e: React.FormEvent) {
    e.preventDefault();
    if (!values.initial_capital || values.initial_capital <= 0) {
      setValidationError(t("errorCapital"));
      return;
    }
    if (!values.start_date || !values.end_date) {
      setValidationError(t("errorDates"));
      return;
    }
    if (values.start_date >= values.end_date) {
      setValidationError(t("errorDateOrder"));
      return;
    }
    // El form usa noValidate (la validación nativa sale en el idioma del
    // navegador, no en el de la página): aquí se replican los min/max de los
    // inputs con mensajes traducidos.
    if (values.start_date < MARKET_DATA_MIN_DATE) {
      setValidationError(
        t("errorStartBeforeData", { date: formatISODateLong(MARKET_DATA_MIN_DATE, locale) }),
      );
      return;
    }
    if (values.end_date > today) {
      setValidationError(t("errorEndAfterToday"));
      return;
    }
    if (values.strategy_name === "model_signal" && !values.model_name) {
      setValidationError(t("errorModel"));
      return;
    }
    // Campos del bloque avanzado: se abre para que el campo culpable se vea.
    const outOfRange = (v: number, min: number, max: number) =>
      !Number.isFinite(v) || v < min || v > max;
    if (
      outOfRange(values.buy_threshold,  thresholdConfig.min, thresholdConfig.max) ||
      outOfRange(values.sell_threshold, thresholdConfig.min, thresholdConfig.max)
    ) {
      setAdvancedOpen(true);
      setValidationError(t("errorThresholdRange", { min: thresholdConfig.min, max: thresholdConfig.max }));
      return;
    }
    if (outOfRange(values.commission_bps, MIN_COMMISSION, MAX_COMMISSION)) {
      setAdvancedOpen(true);
      setValidationError(t("errorCommissionRange", { min: MIN_COMMISSION, max: MAX_COMMISSION }));
      return;
    }
    if (outOfRange(values.slippage_bps, MIN_SLIPPAGE, MAX_SLIPPAGE)) {
      setAdvancedOpen(true);
      setValidationError(t("errorSlippageRange", { min: MIN_SLIPPAGE, max: MAX_SLIPPAGE }));
      return;
    }
    const badContributionCount = contributions?.tranches.some(
      (tr) => tr.start_contribution_n != null
        && (!Number.isInteger(tr.start_contribution_n) || tr.start_contribution_n < 1),
    );
    if (badContributionCount) {
      setValidationError(t("errorContributionCount"));
      return;
    }
    setValidationError(null);
    onSubmit(toBacktestRequest(values, contributions));
  }

  function handleReset() {
    setValues(_defaults);
    setContributions(null);
    setAdvancedOpen(false);
    setValidationError(null);
    onReset?.();
  }

  function confirmReset() {
    handleReset();
    setShowResetConfirm(false);
  }

  const regressionModels = BACKTEST_MODELS.filter((m) => m.task_type === "regression");
  const classificationModels = BACKTEST_MODELS.filter((m) => m.task_type === "classification");

  const selectedTaskType = taskTypeOf(values.model_name);
  const thresholdConfig = THRESHOLD_CONFIG[selectedTaskType];

  function handleModelChange(newModelName: string) {
    const prevTaskType = taskTypeOf(values.model_name);
    const newTaskType = taskTypeOf(newModelName);
    if (newTaskType !== prevTaskType) {
      const cfg = THRESHOLD_CONFIG[newTaskType];
      setValues((prev) => ({
        ...prev,
        model_name: newModelName,
        buy_threshold: cfg.buyDefault,
        sell_threshold: cfg.sellDefault,
      }));
    } else {
      patch("model_name", newModelName);
    }
  }

  // Optuna info-box: read-only best params for tree models in model_signal.
  // Single query using the user-selected granularity + horizon. Los estudios
  // son por-usuario: un anónimo no tiene ninguno, así que la query ni se
  // dispara (evita un 401 inútil) ni el info-box aparece — página de demo,
  // sin CTA de login que la moleste.
  const isOptunaModel = values.strategy_name === "model_signal" && OPTUNA_SIMULACION_MODELS.has(values.model_name);
  const taskTypeForOptuna = values.model_name.endsWith("_clf") ? "classification" : "regression";
  // isOptunaModel && isAuthed cubre las 3 ramas: loading/anonymous ->
  // ambas colapsan a false -> ni se dispara la query ni aparece el
  // info-box (comportamiento ya correcto para "página de demo, no molestar").
  const authStatus = useAuthStatus();
  const isAuthed = authStatus === "authenticated";
  // Mientras se resuelve la sesión, el panel ignora el submit (ni petición
  // ni demo): deshabilitar el botón evita un clic sin reacción visible.
  const submitDisabled = isLoading || authStatus === "loading";
  const optunaQ = useStudyBestParams({
    modelName:   values.model_name,
    granularity: values.granularity,
    horizon:     values.horizon,
    taskType:    taskTypeForOptuna,
    enabled:     isOptunaModel && isAuthed,
  });

  return (
    <Card padding="md" className="space-y-5">
      <form noValidate onSubmit={handleSubmit} className="space-y-5">

        {/* Estrategia */}
        <div className="space-y-1.5">
          <label className="block text-xs font-ui font-semibold text-[var(--text-muted)] uppercase tracking-wider">
            {t("strategy")}
          </label>
          <div className="flex flex-col gap-1.5">
            {STRATEGIES.map((s) => (
              <button
                key={s.value}
                type="button"
                onClick={() => patch("strategy_name", s.value)}
                className={clsx(
                  "w-full text-left px-3 py-2 rounded-md text-sm font-ui transition-colors duration-150 border",
                  values.strategy_name === s.value
                    ? "bg-[var(--accent)] text-[var(--bg-base)] border-[var(--accent)] font-semibold"
                    : "bg-transparent text-[var(--text-primary)] border-[var(--border)] hover:border-[var(--accent)] hover:text-[var(--accent)]"
                )}
              >
                {s.value === "model_signal" ? t("strategyModelSignal") : s.label}
              </button>
            ))}
          </div>
        </div>

        {/* Selector de modelo — solo para model_signal */}
        {values.strategy_name === "model_signal" && (
          <div className="space-y-1.5">
            <LupaTooltip explanation={tT("modelSelector")}>
              <label className="block text-xs font-ui font-semibold text-[var(--text-muted)] uppercase tracking-wider w-fit">
                {t("model")}
              </label>
            </LupaTooltip>
            <ModelSelector
              groups={[
                {
                  heading: t("modelRegression"),
                  models: regressionModels.map((m) => ({ name: m.name, label: tFamilies(m.name as Parameters<typeof tFamilies>[0]) })),
                },
                {
                  heading: t("modelClassification"),
                  models: classificationModels.map((m) => ({ name: m.name, label: tFamilies(m.name as Parameters<typeof tFamilies>[0]) })),
                },
              ]}
              perfMap={perfMap}
              selected={values.model_name}
              onSelect={handleModelChange}
              degenerateTooltip={tT("modelDegenerateTooltip")}
              lowSignalTooltip={tT("modelLowSignalTooltip")}
              lowSignalTag={t("modelLowSignalTag")}
            />
          </div>
        )}

        {/* Selector de granularidad + horizonte + Optuna — solo para model_signal */}
        {values.strategy_name === "model_signal" && (
          <>
        {/* Selector de granularidad */}
        <div className="space-y-1.5">
          <label className="block text-xs font-ui font-semibold text-[var(--text-muted)] uppercase tracking-wider">
            {t("granularityLabel")}
          </label>
          <div className="inline-flex rounded-md overflow-hidden border border-[var(--border)]">
            {GRANULARITY_OPTIONS.map((g) => {
              const active = values.granularity === g;
              return (
                <button
                  key={g}
                  type="button"
                  onClick={() => {
                    const vh = validHorizons(g);
                    const maxH = Math.max(...vh) as BacktestHorizon;
                    setValues((prev) => ({
                      ...prev,
                      granularity: g,
                      ...(prev.horizon > maxH ? { horizon: maxH } : {}),
                    }));
                  }}
                  aria-pressed={active}
                  className={clsx(
                    "px-4 py-1.5 text-xs font-ui font-semibold transition-colors",
                    active
                      ? "bg-[var(--accent)] text-[var(--bg-base)]"
                      : "text-[var(--text-primary)] opacity-70 hover:opacity-100 hover:bg-[var(--bg-card-hover)]"
                  )}
                >
                  {g}
                </button>
              );
            })}
          </div>
        </div>

        {/* Selector de horizonte */}
        <div className="space-y-1.5">
          <label className="block text-xs font-ui font-semibold text-[var(--text-muted)] uppercase tracking-wider">
            {t("horizonLabel")}
          </label>
          <div className="inline-flex rounded-md overflow-hidden border border-[var(--border)]">
            {validHorizons(values.granularity).map((h) => {
              const active = values.horizon === h;
              return (
                <button
                  key={h}
                  type="button"
                  onClick={() => patch("horizon", h)}
                  aria-pressed={active}
                  className={clsx(
                    "px-4 py-1.5 text-xs font-mono font-semibold transition-colors",
                    active
                      ? "bg-[var(--accent)] text-[var(--bg-base)]"
                      : "text-[var(--text-primary)] opacity-70 hover:opacity-100 hover:bg-[var(--bg-card-hover)]"
                  )}
                >
                  {`h=${h}`}
                </button>
              );
            })}
          </div>
        </div>

        {/* Optuna info-box — read-only, informational only. Sin sesión no
            aparece: los estudios son por-usuario y un anónimo no tiene
            ninguno; es una página de demo, no la molestamos con un CTA. */}
        {isOptunaModel && isAuthed && (
          <div
            className="rounded-md border px-3 py-2 text-xs space-y-1"
            style={{ borderColor: "var(--border)", background: "rgba(16,185,129,0.04)" }}
          >
            <p className="font-semibold uppercase tracking-widest text-[10px]" style={{ color: "#10b981" }}>
              Hiperparámetros Optuna
            </p>
            {optunaQ.isLoading && (
              <p style={{ color: "var(--text-muted)" }}>Buscando estudio…</p>
            )}
            {!optunaQ.isLoading && optunaQ.data && (
              <>
                <p style={{ color: "var(--text-muted)" }}>
                  {`Sharpe estudio (h=${values.horizon}):`}{" "}
                  <span className="font-mono" style={{ color: "var(--text-primary)" }}>
                    {optunaQ.data.best_value.toFixed(4)}
                  </span>
                  {" · "}{optunaQ.data.n_trials} trials
                </p>
                <p style={{ color: "var(--text-muted)" }} className="leading-relaxed">
                  El backtest usa el modelo <strong>.pkl</strong> serializado en disco.
                  Para aplicar estos hiperparámetros, reentrena primero desde{" "}
                  <a
                    href={`/modelos/${values.model_name}?granularity=${values.granularity}&horizon=${values.horizon}`}
                    className="underline hover:opacity-80"
                    style={{ color: "var(--accent)" }}
                  >
                    /modelos/{values.model_name}
                  </a>.
                </p>
              </>
            )}
            {!optunaQ.isLoading && !optunaQ.data && (
              <p style={{ color: "var(--text-muted)" }}>
                Sin estudio Optuna para {values.model_name}/{values.granularity}/h={values.horizon}.{" "}
                <a
                  href={`/modelos/${values.model_name}?granularity=${values.granularity}&horizon=${values.horizon}`}
                  className="underline hover:opacity-80"
                  style={{ color: "var(--accent)" }}
                >
                  Lanzar desde /modelos/{values.model_name}
                </a>.
              </p>
            )}
          </div>
        )}
          </>
        )}

        {/* Fechas */}
        <div className="space-y-1.5">
          <label className="block text-xs font-ui font-semibold text-[var(--text-muted)] uppercase tracking-wider">
            {t("period")}
          </label>
          <div className="grid grid-cols-1 sm:grid-cols-2 gap-2">
            <div className="space-y-1 min-w-0">
              <label htmlFor="start_date" className="block text-xs text-[var(--text-muted)] font-ui">
                {t("startDate")}
              </label>
              <input
                id="start_date"
                type="date"
                value={values.start_date}
                min={MARKET_DATA_MIN_DATE}
                onChange={(e) => patch("start_date", e.target.value)}
                className="w-full min-w-0 px-3 py-2 rounded-md text-sm font-ui bg-[var(--bg-card)] border border-[var(--border)] text-[var(--text-primary)] focus:outline-none focus:border-[var(--accent)] transition-colors"
              />
            </div>
            <div className="space-y-1 min-w-0">
              <label htmlFor="end_date" className="block text-xs text-[var(--text-muted)] font-ui">
                {t("endDate")}
              </label>
              <input
                id="end_date"
                type="date"
                value={values.end_date}
                min={values.start_date || MARKET_DATA_MIN_DATE}
                max={today}
                onChange={(e) => patch("end_date", e.target.value)}
                className="w-full min-w-0 px-3 py-2 rounded-md text-sm font-ui bg-[var(--bg-card)] border border-[var(--border)] text-[var(--text-primary)] focus:outline-none focus:border-[var(--accent)] transition-colors"
              />
            </div>
          </div>
        </div>

        {/* Capital inicial */}
        <div className="space-y-1.5">
          <label
            htmlFor="initial_capital"
            className="block text-xs font-ui font-semibold text-[var(--text-muted)] uppercase tracking-wider"
          >
            {t("capitalLabel")}
          </label>
          <div className="relative">
            <input
              id="initial_capital"
              type="text"
              inputMode="numeric"
              value={values.initial_capital === 0 ? "" : String(values.initial_capital)}
              onChange={(e) => {
                const raw = e.target.value.replace(/[^0-9]/g, "");
                const parsed = raw === "" ? 0 : parseInt(raw, 10);
                patch("initial_capital", parsed);
              }}
              placeholder="0"
              className="w-full px-3 py-2 pr-8 rounded-md text-sm font-ui bg-[var(--bg-card)] border border-[var(--border)] text-[var(--text-primary)] focus:outline-none focus:border-[var(--accent)] transition-colors"
            />
            <span className="absolute right-3 top-1/2 -translate-y-1/2 text-xs text-[var(--text-muted)] pointer-events-none">€</span>
          </div>
        </div>

        {/* Régimen fiscal */}
        <LupaTooltip explanation={tT("taxRegime")}>
        <div className="space-y-1.5">
          <label
            htmlFor="tax_regime"
            className="block text-xs font-ui font-semibold text-[var(--text-muted)] uppercase tracking-wider"
          >
            {t("taxRegime")}
          </label>
          <select
            id="tax_regime"
            value={values.tax_regime}
            onChange={(e) => patch("tax_regime", e.target.value as TaxRegime)}
            className="w-full px-3 py-2 rounded-md text-sm font-ui bg-[var(--bg-card)] border border-[var(--border)] text-[var(--text-primary)] focus:outline-none focus:border-[var(--accent)] transition-colors"
          >
            {TAX_REGIMES.map((r) => (
              <option key={r.value} value={r.value}>{r.label}</option>
            ))}
          </select>
        </div>
        </LupaTooltip>

        {/* Bloque avanzado colapsable */}
        <div className="border border-[var(--border)] rounded-md overflow-hidden">
          <button
            type="button"
            onClick={() => setAdvancedOpen((v) => !v)}
            className="w-full flex items-center justify-between px-3 py-2.5 text-xs font-ui font-semibold text-[var(--text-muted)] uppercase tracking-wider hover:text-[var(--text-primary)] transition-colors bg-[var(--bg-card)]"
          >
            {t("advanced")}
            {advancedOpen ? <ChevronUp size={14} /> : <ChevronDown size={14} />}
          </button>

          {advancedOpen && (
            <div className="px-3 pb-4 pt-2 space-y-4 border-t border-[var(--border)]">
              {/* Broker cost selector */}
              <BrokerCostSelector
                initialParams={{
                  commissionBps: values.commission_bps,
                  slippageBps:   values.slippage_bps,
                  brokerPreset:  values.broker_preset,
                }}
                onChange={(p: CostParams) => {
                  patch("commission_bps",  p.commissionBps);
                  patch("slippage_bps",    p.slippageBps);
                  patch("broker_preset",   p.brokerPreset);
                  patch("transaction_cost", (p.commissionBps + p.slippageBps) / 10_000);
                }}
                disabled={isLoading}
              />

              {/* Buy / Sell threshold */}
              <div className="grid grid-cols-1 sm:grid-cols-2 gap-2">
                <LupaTooltip explanation={tT(selectedTaskType === "classification" ? "buyThresholdClf" : "buyThreshold")}>
                <div className="space-y-1">
                  <label htmlFor="buy_threshold" className="block min-h-8 text-xs font-ui text-[var(--text-muted)]">
                    {t(selectedTaskType === "classification" ? "buyThresholdClf" : "buyThreshold")}
                  </label>
                  <input
                    id="buy_threshold"
                    type="number"
                    step={thresholdConfig.step}
                    min={thresholdConfig.min}
                    max={thresholdConfig.max}
                    value={values.buy_threshold}
                    onChange={(e) => patch("buy_threshold", Number(e.target.value))}
                    className="w-full px-2 py-1.5 rounded-md text-xs font-mono bg-[var(--bg-card)] border border-[var(--border)] text-[var(--text-primary)] focus:outline-none focus:border-[var(--accent)] transition-colors"
                  />
                </div>
                </LupaTooltip>
                <LupaTooltip explanation={tT(selectedTaskType === "classification" ? "sellThresholdClf" : "sellThreshold")}>
                <div className="space-y-1">
                  <label htmlFor="sell_threshold" className="block min-h-8 text-xs font-ui text-[var(--text-muted)]">
                    {t(selectedTaskType === "classification" ? "sellThresholdClf" : "sellThreshold")}
                  </label>
                  <input
                    id="sell_threshold"
                    type="number"
                    step={thresholdConfig.step}
                    min={thresholdConfig.min}
                    max={thresholdConfig.max}
                    value={values.sell_threshold}
                    onChange={(e) => patch("sell_threshold", Number(e.target.value))}
                    className="w-full px-2 py-1.5 rounded-md text-xs font-mono bg-[var(--bg-card)] border border-[var(--border)] text-[var(--text-primary)] focus:outline-none focus:border-[var(--accent)] transition-colors"
                  />
                </div>
                </LupaTooltip>
              </div>

              {/* Sizing method */}
              <LupaTooltip explanation={tT("sizingMethod")}>
              <div className="space-y-1.5">
                <p className="text-xs font-ui text-[var(--text-muted)]">{t("sizingMethod")}</p>
                <div className="flex gap-2">
                  {SIZING_METHODS.map((s) => (
                    <label key={s.value} className="flex items-center gap-1.5 cursor-pointer">
                      <input
                        type="radio"
                        name="sizing_method"
                        value={s.value}
                        checked={values.sizing_method === s.value}
                        onChange={() => patch("sizing_method", s.value)}
                        className="accent-[var(--accent)]"
                      />
                      <span className="text-xs font-ui text-[var(--text-primary)]">{s.label}</span>
                    </label>
                  ))}
                </div>
              </div>
              </LupaTooltip>

              {/* Allow short */}
              <LupaTooltip explanation={tT("allowShort")}>
              <label className="flex items-center gap-2 cursor-pointer">
                <input
                  type="checkbox"
                  checked={values.allow_short}
                  onChange={(e) => patch("allow_short", e.target.checked)}
                  className="accent-[var(--accent)] w-4 h-4"
                />
                <span className="text-xs font-ui text-[var(--text-primary)]">{t("allowShort")}</span>
              </label>
              </LupaTooltip>
            </div>
          )}
        </div>

        {/* Aportaciones / Retiradas periódicas */}
        <ContributionsSection value={contributions} onChange={setContributions} />

        {/* Aviso retiradas */}
        {contributions?.tranches.some((tr) => tr.amount < 0) && (
          <div className="flex items-start gap-2 px-3 py-2 rounded-md bg-amber-500/10 border border-amber-500/30 text-amber-400 text-xs font-ui">
            <span className="mt-0.5 shrink-0">⚠</span>
            <span>{t("withdrawalWarning")}</span>
          </div>
        )}

        {/* Error de validación */}
        {validationError && (
          <p className="text-xs text-red-500 font-ui">{validationError}</p>
        )}

        {/* Submit */}
        <button
          type="submit"
          disabled={submitDisabled}
          className={clsx(
            "w-full py-2.5 rounded-md text-sm font-ui font-semibold transition-all duration-150",
            submitDisabled
              ? "bg-[var(--accent)] opacity-60 cursor-not-allowed text-[var(--bg-base)]"
              : "bg-[var(--accent)] hover:brightness-110 text-[var(--bg-base)] cursor-pointer"
          )}
        >
          {isLoading ? t("running") : t("run")}
        </button>

        {/* Reset — visually secondary, separated from the primary submit action */}
        <div className="pt-2 border-t border-[var(--border)]">
          <button
            type="button"
            onClick={() => setShowResetConfirm(true)}
            disabled={isLoading}
            className="w-full mt-2 py-2 rounded-md text-xs font-ui font-medium text-[var(--text-muted)] border border-[var(--border)] bg-transparent hover:text-[var(--text-primary)] hover:border-[var(--accent)] transition-colors duration-150 disabled:opacity-50 disabled:cursor-not-allowed"
          >
            {t("reset")}
          </button>
        </div>
      </form>

      {showResetConfirm && (
        <ConfirmDialog
          titleId="backtest-reset-confirm-title"
          title={t("resetConfirmTitle")}
          message={t("resetConfirmMessage")}
          cancelLabel={t("resetConfirmCancel")}
          acceptLabel={t("resetConfirmAccept")}
          onCancel={() => setShowResetConfirm(false)}
          onConfirm={confirmReset}
        />
      )}
    </Card>
  );
}

BacktestSetupForm.displayName = "BacktestSetupForm";
