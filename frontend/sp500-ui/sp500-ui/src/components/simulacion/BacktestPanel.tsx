"use client";

import { useState, useEffect, useRef } from "react";
import Link from "next/link";
import { usePathname, useSearchParams } from "next/navigation";
import { useTranslations, useLocale } from "next-intl";
import { AlertCircle } from "lucide-react";
import { BacktestSetupForm } from "./BacktestSetupForm";
import { BacktestEquityChart } from "./BacktestEquityChart";
import { BacktestDrawdownChart } from "./BacktestDrawdownChart";
import { BacktestMetricsCard } from "./BacktestMetricsCard";
import { BacktestTaxCard } from "./BacktestTaxCard";
import { BacktestAIAnalysis } from "./BacktestAIAnalysis";
import { InSampleWarning } from "./InSampleWarning";
import { DataRangeNotice } from "./DataRangeNotice";
import { EmptyState } from "@/components/common/EmptyState";
import { useBacktestRun } from "@/lib/api/hooks";
import { STRATEGIES } from "@/lib/constants/backtest";
import type { BacktestRequest, BacktestResponse } from "@/lib/api/types";
import { CostsBreakdownBadge } from "@/components/BrokerCostSelector";
import { isUnauthorized, getRateLimitInfo, apiErrorMessage } from "@/lib/api/client";
import { isEmailNotVerified } from "@/lib/auth/api";
import { useAuthStatus } from "@/lib/auth/useAuthStatus";
import { useAuthStore } from "@/lib/auth/store";
import { BACKTEST_RESULT_KEY } from "@/lib/auth/sessionScopedStorage";

// ─── sessionStorage helpers (safe in SSR / private-mode) ─────────────────────

/** Resultado de ejemplo servido como estático — no pasa por /api. */
const DEMO_URL = "/demo/backtest_demo.json";

function safeGet<T>(key: string): T | null {
  try { return JSON.parse(sessionStorage.getItem(key) ?? "null") as T; }
  catch { return null; }
}
function safeSet(key: string, value: unknown): void {
  try { sessionStorage.setItem(key, JSON.stringify(value)); }
  catch { /* quota exceeded or SSR — ignore */ }
}

// ─────────────────────────────────────────────────────────────────────────────

interface RunResult {
  primary: BacktestResponse;
  strategyLabel: string;
  strategyName: string;
  modelName?: string | null;
  horizon?: number | null;
  /** Fechas pedidas, para compararlas con primary.start_date/end_date (las reales). */
  requestedStartDate?: string | null;
  requestedEndDate?: string | null;
  /** Separate benchmark run (optional — not performed in the current UI). */
  benchmark?: BacktestResponse;
}

export function BacktestPanel() {
  const t = useTranslations("simulacion");
  const tAuth = useTranslations("auth.gate");
  const tRate = useTranslations("common.rateLimit");
  const locale = useLocale();
  const pathname = usePathname();
  const searchP = useSearchParams();
  const { run, isLoading, error } = useBacktestRun();
  const authStatus = useAuthStatus();

  // Bloqueo proactivo para anónimos (mismo patrón que OptimizationPanel):
  // sin sesión no se llama a /api/backtest; se muestra la CTA de login y un
  // resultado de ejemplo precalculado. El 401/403 real del backend sigue
  // clasificándose abajo como red de seguridad (token caducado, email sin
  // verificar).
  const [showLoginHint, setShowLoginHint] = useState(false);
  const [demoLoading, setDemoLoading]     = useState(false);
  const [demoError, setDemoError]         = useState(false);
  const redirectQS = searchP.toString();
  const redirectTarget = `${pathname}${redirectQS ? `?${redirectQS}` : ""}`;
  const loginHref  = `/${locale}/login?redirect=${encodeURIComponent(redirectTarget)}`;
  const verifyHref = `/${locale}/verificar?redirect=${encodeURIComponent(redirectTarget)}`;

  const rateLimit = getRateLimitInfo(error);
  const hoursUntilReset =
    rateLimit?.retryAfterSeconds != null
      ? Math.max(1, Math.ceil(rateLimit.retryAfterSeconds / 3600))
      : null;
  // Restore last result from sessionStorage so it survives locale/theme changes.
  const [result, setResult] = useState<RunResult | null>(
    () => safeGet<RunResult>(BACKTEST_RESULT_KEY),
  );

  // Persist result every time it changes. El ejemplo no se persiste: tras
  // iniciar sesión y volver, no debe reaparecer como si fuera del usuario.
  useEffect(() => {
    safeSet(BACKTEST_RESULT_KEY, result?.primary.is_demo ? null : result);
  }, [result]);

  // clearSession() ya borra el sessionStorage, pero logout no navega: el
  // panel sigue montado con el resultado y el formulario de la cuenta
  // anterior en memoria. Al perder la sesión (logout o 401 sin refresh
  // posible) se vacía el resultado y se remonta el formulario, que relee
  // un storage ya vacío y vuelve a los valores por defecto. Solo en la
  // transición authenticated → anonymous: loading → anonymous (visitante
  // que carga la página) no tiene nada que limpiar.
  const prevAuthStatus = useRef(authStatus);
  const [formKey, setFormKey] = useState(0);
  useEffect(() => {
    if (prevAuthStatus.current === "authenticated" && authStatus === "anonymous") {
      setResult(null);
      setShowLoginHint(false);
      setFormKey((k) => k + 1);
    }
    prevAuthStatus.current = authStatus;
  }, [authStatus]);

  async function loadDemo() {
    setDemoLoading(true);
    setDemoError(false);
    try {
      const res = await fetch(DEMO_URL);
      if (!res.ok) throw new Error(`HTTP ${res.status}`);
      const demo = (await res.json()) as BacktestResponse;
      setResult({
        primary:       { ...demo, is_demo: true },
        strategyLabel: STRATEGIES.find((s) => s.value === "buy_and_hold")?.label ?? "buy_and_hold",
        strategyName:  "buy_and_hold",
      });
    } catch {
      setDemoError(true);
    } finally {
      setDemoLoading(false);
    }
  }

  async function handleSubmit(params: BacktestRequest) {
    // "loading" (refresh silencioso en vuelo) no dispara nada: ni petición
    // ni demo, para no mentir en esa ventana. Solo "anonymous" cae a demo.
    if (authStatus !== "authenticated") {
      if (authStatus === "anonymous") {
        setShowLoginHint(true);
        await loadDemo();
      }
      return;
    }
    setShowLoginHint(false);

    const strategyLabel =
      STRATEGIES.find((s) => s.value === params.strategy_name)?.label ??
      params.strategy_name;

    // Si la estrategia ya es buy_and_hold, solo una llamada;
    // en otro caso lanzamos en paralelo para tener benchmark real.
    let primary: BacktestResponse;

    if (params.strategy_name === "buy_and_hold") {
      primary = await run(params);
    } else {
      [primary] = await Promise.all([
        run(params),
        // El benchmark se calcula desde benchmark_value en la curve principal
        // El backend ya incluye benchmark_value en cada punto, no necesitamos
        // una segunda llamada separada.
        Promise.resolve(null),
      ]);
    }

    // Si la sesión murió mientras la petición estaba en vuelo, el resultado
    // es de la cuenta anterior: no pintarlo ni persistirlo.
    if (useAuthStore.getState().status !== "authenticated") return;

    setResult({
      primary,
      strategyLabel,
      strategyName: params.strategy_name,
      modelName:    params.model_name ?? null,
      horizon:      params.horizon    ?? null,
      requestedStartDate: params.start_date,
      requestedEndDate:   params.end_date,
    });
  }

  const hasResult = result !== null;
  const isDemo    = result?.primary.is_demo === true;
  const busy      = isLoading || demoLoading;

  return (
    <div className="flex flex-col lg:flex-row gap-6 lg:gap-8 items-start">
      {/* Columna izquierda: formulario */}
      <div className="w-full lg:w-[380px] shrink-0">
        <BacktestSetupForm key={formKey} onSubmit={handleSubmit} isLoading={busy} onReset={() => setResult(null)} />
      </div>

      {/* Columna derecha: resultados */}
      <div className="flex-1 min-w-0 space-y-5">
        {/* Sin sesión: CTA de login en vez de lanzar la simulación */}
        {showLoginHint && authStatus === "anonymous" && (
          <div className="flex items-start gap-3 px-4 py-3 rounded-md bg-[rgba(59,130,246,0.08)] border border-blue-500/30 text-[var(--text-muted)]">
            <AlertCircle size={16} className="mt-0.5 shrink-0" />
            <p className="text-sm font-ui">
              {t("demoLoginMsg")}{" "}
              <Link href={loginHref} className="font-semibold text-[var(--accent)] hover:underline">
                {tAuth("loginCta")}
              </Link>
            </p>
          </div>
        )}

        {demoError && !demoLoading && (
          <div className="flex items-start gap-3 px-4 py-3 rounded-md bg-red-500/10 border border-red-500/30 text-red-400">
            <AlertCircle size={16} className="mt-0.5 shrink-0" />
            <p className="text-sm font-ui">{t("demoLoadError")}</p>
          </div>
        )}

        {/* Error — clasificado por status/detail, igual que OptimizationPanel */}
        {!!error && isUnauthorized(error) && (
          <div className="flex items-start gap-3 px-4 py-3 rounded-md bg-[rgba(59,130,246,0.08)] border border-blue-500/30 text-[var(--text-muted)]">
            <AlertCircle size={16} className="mt-0.5 shrink-0" />
            <p className="text-sm font-ui">
              {tAuth("simulateMsg")}{" "}
              <Link href={loginHref} className="font-semibold text-[var(--accent)] hover:underline">
                {tAuth("loginCta")}
              </Link>
            </p>
          </div>
        )}

        {!!error && isEmailNotVerified(error) && (
          <div className="flex items-start gap-3 px-4 py-3 rounded-md bg-[rgba(59,130,246,0.08)] border border-blue-500/30 text-[var(--text-muted)]">
            <AlertCircle size={16} className="mt-0.5 shrink-0" />
            <p className="text-sm font-ui">
              {tAuth("emailVerificationMsg")}{" "}
              <Link href={verifyHref} className="font-semibold text-[var(--accent)] hover:underline">
                {tAuth("verifyEmailCta")}
              </Link>
            </p>
          </div>
        )}

        {!!error && rateLimit && (
          <div className="flex items-start gap-3 px-4 py-3 rounded-md bg-amber-500/10 border border-amber-500/30 text-amber-400">
            <AlertCircle size={16} className="mt-0.5 shrink-0" />
            <p className="text-sm font-ui">
              {rateLimit.reason === "daily_quota_exceeded"
                ? tRate("dailyQuotaMsg", { hours: hoursUntilReset ?? "?" })
                : tRate("busyMsg")}
            </p>
          </div>
        )}

        {!!error && !isUnauthorized(error) && !isEmailNotVerified(error) && !rateLimit && (
          <div className="flex items-start gap-3 px-4 py-3 rounded-md bg-red-500/10 border border-red-500/30 text-red-400">
            <AlertCircle size={16} className="mt-0.5 shrink-0" />
            <p className="text-sm font-ui">{apiErrorMessage(error, t("error"))}</p>
          </div>
        )}

        {/* Estado vacío */}
        {!hasResult && !busy && !error && !demoError && (
          <EmptyState
            title={t("emptyTitle")}
            description={t("emptyDescription")}
            imageSrc="/illustrations/icarus-builder.png"
          />
        )}

        {/* Skeleton de carga */}
        {busy && (
          <div className="space-y-4 animate-pulse">
            <div className="h-[320px] rounded-md bg-[var(--bg-card)] border border-[var(--border)]" />
            <div className="h-[180px] rounded-md bg-[var(--bg-card)] border border-[var(--border)]" />
            <div className="h-32 rounded-md bg-[var(--bg-card)] border border-[var(--border)]" />
            <div className="h-24 rounded-md bg-[var(--bg-card)] border border-[var(--border)]" />
          </div>
        )}

        {/* Resultados */}
        {hasResult && !busy && result && (
          <>
            <InSampleWarning
              strategyName={result.strategyName}
              modelTrainedAt={result.primary.model_trained_at}
            />
            <DataRangeNotice
              requestedStartDate={result.requestedStartDate}
              requestedEndDate={result.requestedEndDate}
              actualStartDate={result.primary.start_date}
              actualEndDate={result.primary.end_date}
            />
            {/* El marcador de posición del demo trae la curva vacía; el
                drawdown asume al menos un punto. */}
            {result.primary.equity_curve.length > 0 && (
              <>
                <BacktestEquityChart
                  curve={result.primary.equity_curve}
                  strategyLabel={result.strategyLabel}
                  contributionEvents={result.primary.contribution_events ?? undefined}
                />
                <BacktestDrawdownChart curve={result.primary.equity_curve} />
              </>
            )}
            <BacktestMetricsCard
              metrics={result.primary.metrics}
              totalContributedEur={result.primary.total_contributed_eur}
              totalWithdrawnEur={result.primary.total_withdrawn_eur}
              taxFromWithdrawals={result.primary.tax_impact_from_withdrawals_eur}
              twr={result.primary.twr ?? null}
              mwr={result.primary.mwr ?? null}
              benchmarkTwr={result.benchmark?.twr ?? null}
              benchmarkMwr={result.benchmark?.mwr ?? null}
              hasBenchmarkContributions={(result.primary.contribution_events?.length ?? 0) > 0}
              isDemo={isDemo}
            />
            <BacktestTaxCard data={result.primary} />
            {result.primary.costs_breakdown && (
              <CostsBreakdownBadge
                commissionEur={result.primary.costs_breakdown.commission_total_eur}
                slippageEur={result.primary.costs_breakdown.slippage_total_eur}
                totalEur={result.primary.costs_breakdown.total_eur}
                asPct={result.primary.costs_breakdown.as_pct_of_capital}
              />
            )}
            <BacktestAIAnalysis
              result={result.primary}
              strategyName={result.strategyName}
              modelName={result.modelName}
              horizon={result.horizon}
              locale={locale}
              disabled={isDemo}
            />
          </>
        )}
      </div>
    </div>
  );
}

BacktestPanel.displayName = "BacktestPanel";
