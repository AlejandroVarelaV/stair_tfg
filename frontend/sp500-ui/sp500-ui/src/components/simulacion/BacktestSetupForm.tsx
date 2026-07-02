"use client";

import { useState, useMemo, useEffect } from "react";
import { useTranslations } from "next-intl";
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
import type { BacktestRequest, StrategyName, SizingMethod, TaxRegime, PeriodicContributions } from "@/lib/api/types";
import { LupaTooltip } from "@/components/common/LupaTooltip";
import { useModelsPerformance } from "@/lib/api/hooks";
import { useStudyBestParams } from "@/lib/api/hooks/useOptimization";
import { validHorizons } from "@/lib/utils/valid-horizons";

const OPTUNA_SIMULACION_MODELS = new Set(["xgboost", "xgboost_clf", "random_forest", "random_forest_clf"]);
import { ContributionsSection } from "./ContributionsSection";
import { BrokerCostSelector, type CostParams } from "@/components/BrokerCostSelector";

// ─── sessionStorage helpers (safe in SSR / private-mode) ─────────────────────

const FORM_KEY = "backtest_last_form";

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

export function BacktestSetupForm({ onSubmit, isLoading }: Props) {
  const t  = useTranslations("simulacion.form");
  const tT = useTranslations("simulacion.tooltips");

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
    () => safeGet<PersistedForm>(FORM_KEY)?.values ?? _defaults,
  );

  const [advancedOpen, setAdvancedOpen] = useState(false);
  const [contributions, setContributions] = useState<PeriodicContributions | null>(
    () => safeGet<PersistedForm>(FORM_KEY)?.contributions ?? null,
  );

  // Persist form state every time values or contributions change.
  useEffect(() => {
    safeSet(FORM_KEY, { values, contributions } satisfies PersistedForm);
  }, [values, contributions]);
  const [validationError, setValidationError] = useState<string | null>(null);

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
    const map = new Map<string, string>();
    if (!perfData?.models) return map;
    for (const item of perfData.models) {
      const s = item.oos_metrics?.sharpe_ratio_oos;
      if (s != null) map.set(item.model_name, `Sharpe ${s.toFixed(2)}`);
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
    if (values.strategy_name === "model_signal" && !values.model_name) {
      setValidationError(t("errorModel"));
      return;
    }
    setValidationError(null);
    onSubmit(toBacktestRequest(values, contributions));
  }

  const regressionModels = BACKTEST_MODELS.filter((m) => m.task_type === "regression");
  const classificationModels = BACKTEST_MODELS.filter((m) => m.task_type === "classification");

  // Optuna info-box: read-only best params for tree models in model_signal.
  // Single query using the user-selected granularity + horizon.
  const isOptunaModel = values.strategy_name === "model_signal" && OPTUNA_SIMULACION_MODELS.has(values.model_name);
  const taskTypeForOptuna = values.model_name.endsWith("_clf") ? "classification" : "regression";
  const optunaQ = useStudyBestParams({
    modelName:   values.model_name,
    granularity: values.granularity,
    horizon:     values.horizon,
    taskType:    taskTypeForOptuna,
    enabled:     isOptunaModel,
  });

  return (
    <Card padding="md" className="space-y-5">
      <form onSubmit={handleSubmit} className="space-y-5">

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
          <LupaTooltip explanation={tT("modelSelector")}>
          <div className="space-y-1.5">
            <label
              htmlFor="model_name"
              className="block text-xs font-ui font-semibold text-[var(--text-muted)] uppercase tracking-wider"
            >
              {t("model")}
            </label>
            <select
              id="model_name"
              value={values.model_name}
              onChange={(e) => patch("model_name", e.target.value)}
              className="w-full px-3 py-2 rounded-md text-sm font-ui bg-[var(--bg-card)] border border-[var(--border)] text-[var(--text-primary)] focus:outline-none focus:border-[var(--accent)] transition-colors"
            >
              <optgroup label={t("modelRegression")}>
                {regressionModels.map((m) => {
                  const metric = perfMap.get(m.name);
                  return (
                    <option key={m.name} value={m.name}>
                      {metric ? `${m.label} — ${metric}` : m.label}
                    </option>
                  );
                })}
              </optgroup>
              <optgroup label={t("modelClassification")}>
                {classificationModels.map((m) => {
                  const metric = perfMap.get(m.name);
                  return (
                    <option key={m.name} value={m.name}>
                      {metric ? `${m.label} — ${metric}` : m.label}
                    </option>
                  );
                })}
              </optgroup>
            </select>
          </div>
          </LupaTooltip>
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

        {/* Optuna info-box — read-only, informational only */}
        {isOptunaModel && (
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
                <LupaTooltip explanation={tT("buyThreshold")}>
                <div className="space-y-1">
                  <label htmlFor="buy_threshold" className="block text-xs font-ui text-[var(--text-muted)]">
                    {t("buyThreshold")}
                  </label>
                  <input
                    id="buy_threshold"
                    type="number"
                    step={0.001}
                    min={-0.1}
                    max={0.1}
                    value={values.buy_threshold}
                    onChange={(e) => patch("buy_threshold", Number(e.target.value))}
                    className="w-full px-2 py-1.5 rounded-md text-xs font-mono bg-[var(--bg-card)] border border-[var(--border)] text-[var(--text-primary)] focus:outline-none focus:border-[var(--accent)] transition-colors"
                  />
                </div>
                </LupaTooltip>
                <LupaTooltip explanation={tT("sellThreshold")}>
                <div className="space-y-1">
                  <label htmlFor="sell_threshold" className="block text-xs font-ui text-[var(--text-muted)]">
                    {t("sellThreshold")}
                  </label>
                  <input
                    id="sell_threshold"
                    type="number"
                    step={0.001}
                    min={-0.1}
                    max={0.1}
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
          disabled={isLoading}
          className={clsx(
            "w-full py-2.5 rounded-md text-sm font-ui font-semibold transition-all duration-150",
            isLoading
              ? "bg-[var(--accent)] opacity-60 cursor-not-allowed text-[var(--bg-base)]"
              : "bg-[var(--accent)] hover:brightness-110 text-[var(--bg-base)] cursor-pointer"
          )}
        >
          {isLoading ? t("running") : t("run")}
        </button>
      </form>
    </Card>
  );
}

BacktestSetupForm.displayName = "BacktestSetupForm";
