"use client";

/**
 * OptimizationPanel (redesigned for /modelos/[name], Prompt D.1)
 *
 * Full-page panel for the model detail view. Shows:
 *  1. Current study state (accumulated trials, best Sharpe, last run)
 *  2. n_trials selector + launch / add-more-trials button
 *  3. "Start from scratch" button with confirmation modal
 *  4. Running job: progress bar with session vs accumulated distinction
 *  5. Done: summary + hint to retrain
 *  6. HyperparamsDisplay (best params card)
 *  7. OptunaConvergenceChart (only when n_trials ≥ 3)
 *
 * Only shown for tree models (xgboost, random_forest, *_clf).
 * The caller (detail page) is responsible for gating on model family.
 */

import { useState, useId, useEffect, useRef } from "react";
import Link from "next/link";
import { useRouter, useSearchParams, usePathname } from "next/navigation";
import { useQueryClient } from "@tanstack/react-query";
import { useLocale, useTranslations } from "next-intl";
import {
  useLaunchOptimization,
  useOptimization,
  useCancelOptimization,
  useStudyTrials,
  useStudyBestParams,
  useDeleteStudy,
} from "@/lib/api/hooks/useOptimization";
import { useAuthStatus } from "@/lib/auth/useAuthStatus";
import { useAuthStore } from "@/lib/auth/store";
import { isEmailNotVerified } from "@/lib/auth/api";
import type { OptimizationStatus } from "@/lib/api/types";
import { OptunaConvergenceChart } from "./OptunaConvergenceChart";
import { HyperparamsDisplay } from "./HyperparamsDisplay";

// ── Styling constants ─────────────────────────────────────────────────────── //
const GREEN  = "#10b981";
const AMBER  = "#f59e0b";
const RED    = "#ef4444";
const GREY   = "#6b7280";
const BLUE   = "#3b82f6";
const ACCENT = "var(--accent)";
const MUTED  = "var(--text-muted)";
const PRIMARY = "var(--text-primary)";
const BORDER  = "var(--border)";

const N_TRIALS_OPTIONS = [5, 25, 50, 100] as const;
const ACTIVE: OptimizationStatus[] = ["pending", "running"];

// ── Helpers ───────────────────────────────────────────────────────────────── //
function fmtDuration(sec: number | null): string {
  if (sec == null || sec < 0) return "—";
  const m = Math.floor(sec / 60), s = sec % 60;
  return `${m}:${String(s).padStart(2, "0")}`;
}

function StatusPill({ status }: { status: OptimizationStatus }) {
  const LABELS: Record<OptimizationStatus, { label: string; color: string }> = {
    pending:   { label: "Iniciando…",  color: BLUE  },
    running:   { label: "En progreso", color: ACCENT },
    done:      { label: "Completada",  color: GREEN  },
    failed:    { label: "Error",       color: RED    },
    timeout:   { label: "Timeout",     color: AMBER  },
    cancelled: { label: "Cancelada",   color: GREY   },
  };
  const { label, color } = LABELS[status];
  return (
    <span
      className="text-[9px] uppercase tracking-widest font-bold px-2 py-0.5 rounded"
      style={{ background: `${color}22`, color }}
    >
      {label}
    </span>
  );
}

// ── Confirmation modal ────────────────────────────────────────────────────── //
function ConfirmModal({
  studyName,
  nTrials,
  onConfirm,
  onCancel,
  isPending,
}: {
  studyName:  string;
  nTrials:    number;
  onConfirm:  () => void;
  onCancel:   () => void;
  isPending:  boolean;
}) {
  return (
    <div
      className="fixed inset-0 z-50 flex items-center justify-center"
      style={{ background: "rgba(0,0,0,0.5)" }}
      onClick={onCancel}
    >
      <div
        className="rounded-xl border p-6 shadow-xl max-w-md w-full mx-4 space-y-4"
        style={{ background: "var(--bg-card)", borderColor: BORDER }}
        onClick={(e) => e.stopPropagation()}
      >
        <h3 className="font-display font-bold text-lg" style={{ color: PRIMARY }}>
          ¿Empezar desde cero?
        </h3>
        <p className="text-sm" style={{ color: MUTED }}>
          Vas a eliminar <strong style={{ color: PRIMARY }}>{nTrials} trials acumulados</strong> del
          estudio <code className="font-mono text-xs">{studyName}</code>.
          Esta acción es <strong style={{ color: RED }}>irreversible</strong>.
        </p>
        <div className="flex justify-end gap-3">
          <button
            onClick={onCancel}
            disabled={isPending}
            className="px-4 py-2 rounded text-sm border hover:opacity-80 disabled:opacity-40"
            style={{ borderColor: BORDER, color: MUTED }}
          >
            Cancelar
          </button>
          <button
            onClick={onConfirm}
            disabled={isPending}
            className="px-4 py-2 rounded text-sm font-semibold hover:opacity-80 disabled:opacity-40"
            style={{ background: RED, color: "#fff" }}
          >
            {isPending ? "Eliminando…" : "Sí, empezar de cero"}
          </button>
        </div>
      </div>
    </div>
  );
}

const HORIZON_OPTIONS = [1, 5, 21] as const;

// ── Main component ────────────────────────────────────────────────────────── //
export interface OptimizationPanelProps {
  modelName:      string;
  granularity:    "daily" | "weekly" | "monthly";
  defaultHorizon?: 1 | 5 | 21;
  taskType?:      string;
}

export function OptimizationPanel({
  modelName,
  granularity,
  defaultHorizon = 21,
  taskType,
}: OptimizationPanelProps) {
  const t          = useTranslations("modelos.optuna");
  const tAuth      = useTranslations("auth.gate");
  const locale     = useLocale();
  const panelId    = useId();
  const authStatus = useAuthStatus();
  const user       = useAuthStore((s) => s.user);
  // Para gates de "disparar o no" (enabled de queries, clic de acción):
  // loading y anonymous deben comportarse igual (no disparar nada). Para
  // decidir QUÉ pintar hace falta el tri-estado completo (ver más abajo).
  const isAuthed     = authStatus === "authenticated";
  // is_verified sale del store, igual que en /verificar — no se llama a
  // fetchMe() aquí, el 403 de /optimize es la red de seguridad para el caso
  // en que este dato esté obsoleto.
  const isUnverified = isAuthed && user != null && !user.is_verified;

  // ── URL-driven horizon ─────────────────────────────────────────────────── //
  const searchP   = useSearchParams();
  const pathname  = usePathname();
  const router    = useRouter();

  const loginHref = `/${locale}/login?redirect=${encodeURIComponent(
    `${pathname}${searchP.toString() ? `?${searchP.toString()}` : ""}`
  )}`;
  const verifyHref = `/${locale}/verificar?redirect=${encodeURIComponent(
    `${pathname}${searchP.toString() ? `?${searchP.toString()}` : ""}`
  )}`;

  const horizonRaw = parseInt(searchP.get("horizon") ?? "", 10);
  const horizon: 1 | 5 | 21 = (HORIZON_OPTIONS as readonly number[]).includes(horizonRaw)
    ? (horizonRaw as 1 | 5 | 21)
    : defaultHorizon;

  function setHorizon(h: 1 | 5 | 21) {
    const next = new URLSearchParams(searchP.toString());
    next.set("horizon", String(h));
    router.replace(`${pathname}?${next.toString()}`, { scroll: false });
  }

  const derivedTaskType = taskType ?? (modelName.endsWith("_clf") ? "classification" : "regression");

  const studyParams = { modelName, granularity, horizon, taskType: derivedTaskType };

  // ── State ──────────────────────────────────────────────────────────────── //
  // jobIds is keyed by horizon so switching tabs preserves per-horizon job tracking
  const [jobIds,      setJobIds]      = useState<Partial<Record<1|5|21, string>>>({});
  const jobId = jobIds[horizon] ?? null;
  const [nTrials,      setNTrials]      = useState<number>(50);
  const [confirmOpen,  setConfirmOpen]  = useState(false);
  const [showLoginHint, setShowLoginHint] = useState(false);
  const [showVerifyHint, setShowVerifyHint] = useState(false);

  // ── Queries ────────────────────────────────────────────────────────────── //
  const { data: status }     = useOptimization(jobId);
  // Sin sesión no hay estudio propio que pedir — disparar solo produce un 401 inútil.
  const trialQ               = useStudyTrials({ ...studyParams, hasActiveJob: ACTIVE.includes(status?.status as OptimizationStatus), enabled: isAuthed });
  const bestParamsQ          = useStudyBestParams({ ...studyParams, enabled: isAuthed });

  // Badge counts for all horizon tabs (shared cache key with trialQ when horizons match)
  const badge1  = useStudyTrials({ modelName, granularity, horizon: 1,  taskType: derivedTaskType, enabled: isAuthed });
  const badge5  = useStudyTrials({ modelName, granularity, horizon: 5,  taskType: derivedTaskType, enabled: isAuthed });
  const badge21 = useStudyTrials({ modelName, granularity, horizon: 21, taskType: derivedTaskType, enabled: isAuthed });
  const badgeTrials: Record<1|5|21, number | undefined> = {
    1:  badge1.data?.n_trials,
    5:  badge5.data?.n_trials,
    21: badge21.data?.n_trials,
  };

  // ── Mutations ──────────────────────────────────────────────────────────── //
  const launchMut   = useLaunchOptimization();
  const cancelMut   = useCancelOptimization(jobId);
  const deleteMut   = useDeleteStudy(studyParams);

  // ── Derived ────────────────────────────────────────────────────────────── //
  const currentStatus = status?.status ?? null;
  const isActive      = ACTIVE.includes(currentStatus as OptimizationStatus);
  const snap          = status?.n_trials_study_at_start ?? 0;
  const sessionDone   = Math.max(0, (status?.n_trials_done ?? 0) - snap);
  const pct           = nTrials > 0 ? Math.round((sessionDone / nTrials) * 100) : 0;

  const studyTrials  = trialQ.data?.n_trials ?? 0;
  const studyBest    = trialQ.data?.best_value;
  const hasStudy     = studyTrials > 0;

  // ── Invalidate study queries when job transitions active → terminal ─────── //
  const queryClient  = useQueryClient();
  const prevStatusRef = useRef<OptimizationStatus | null>(null);
  useEffect(() => {
    const prev = prevStatusRef.current;
    const curr = currentStatus as OptimizationStatus | null;
    prevStatusRef.current = curr;
    if (prev && ACTIVE.includes(prev) && curr && !ACTIVE.includes(curr)) {
      queryClient.invalidateQueries({ queryKey: ["study-best-params", modelName, granularity, horizon, derivedTaskType] });
      queryClient.invalidateQueries({ queryKey: ["study-trials",      modelName, granularity, horizon, derivedTaskType] });
    }
  }, [currentStatus]); // eslint-disable-line react-hooks/exhaustive-deps

  function handleLaunch() {
    if (!isAuthed) {
      setShowLoginHint(true);
      return;
    }
    if (isUnverified) {
      setShowVerifyHint(true);
      return;
    }
    setShowLoginHint(false);
    setShowVerifyHint(false);
    launchMut.mutate(
      { model_name: modelName, granularity, horizon, task_type: derivedTaskType, n_trials: nTrials },
      {
        onSuccess: (res) => setJobIds(prev => ({ ...prev, [horizon]: res.job_id })),
        onError: (err) => {
          // Red de seguridad para is_verified obsoleto en el store: el 403
          // real del backend manda por encima del gate proactivo de arriba.
          if (isEmailNotVerified(err)) {
            router.push(verifyHref);
          }
        },
      }
    );
  }

  function handleDeleteConfirm() {
    deleteMut.mutate(undefined, {
      onSuccess: () => {
        setConfirmOpen(false);
        setJobIds(prev => { const n = { ...prev }; delete n[horizon]; return n; });
        launchMut.reset();
      },
    });
  }

  // ── Render ─────────────────────────────────────────────────────────────── //
  return (
    <>
      {/* Confirmation modal */}
      {confirmOpen && (
        <ConfirmModal
          studyName={`${modelName}_${granularity}_${horizon}d_${derivedTaskType}`}
          nTrials={studyTrials}
          onConfirm={handleDeleteConfirm}
          onCancel={() => setConfirmOpen(false)}
          isPending={deleteMut.isPending}
        />
      )}

      <div id={panelId} className="space-y-6">

        {/* ── Section header ───────────────────────────────────────────── */}
        <div className="flex items-start justify-between flex-wrap gap-3">
          <div>
            <h3 className="font-display font-bold text-lg" style={{ color: PRIMARY }}>
              {t("sectionTitle")}
            </h3>
            <p className="text-xs mt-0.5" style={{ color: MUTED }}>
              {t("sectionSubtitle", { model: modelName, h: horizon, gran: granularity })}
            </p>
          </div>
          {currentStatus && <StatusPill status={currentStatus} />}
        </div>

        {/* ── Horizon tabs ─────────────────────────────────────────────── */}
        <div className="flex items-center gap-3 flex-wrap">
          <span
            className="text-[11px] uppercase tracking-widest font-display font-semibold"
            style={{ color: MUTED }}
          >
            {t("horizonLabel")}:
          </span>
          <div
            role="group"
            aria-label={t("horizonLabel")}
            className="inline-flex rounded-md overflow-hidden border"
            style={{ borderColor: BORDER }}
          >
            {HORIZON_OPTIONS.map((h) => {
              const active   = horizon === h;
              const count    = badgeTrials[h];
              const hasJobH  = !!(jobIds[h]);
              return (
                <button
                  key={h}
                  onClick={() => setHorizon(h)}
                  aria-pressed={active}
                  className={`px-3 py-1.5 text-xs font-mono font-semibold transition-colors flex items-center gap-1 ${
                    active ? "text-[#080c10]" : "opacity-70 hover:opacity-100"
                  }`}
                  style={{ background: active ? ACCENT : undefined, color: active ? "#080c10" : PRIMARY }}
                >
                  {`h=${h}`}
                  {count != null && count > 0 && (
                    <span
                      className="text-[10px] font-mono font-normal"
                      style={{ color: active ? "#080c10" : GREEN }}
                    >
                      ({count})
                    </span>
                  )}
                  {hasJobH && !active && (
                    <span
                      className="inline-block w-1.5 h-1.5 rounded-full animate-pulse"
                      style={{ background: AMBER }}
                      title="Job activo"
                    />
                  )}
                </button>
              );
            })}
          </div>
        </div>

        {/* ── Study state banner ───────────────────────────────────────── */}
        {hasStudy && (
          <div
            className="rounded-lg border px-4 py-3 text-xs space-y-0.5"
            style={{ borderColor: BORDER, background: "rgba(16,185,129,0.06)" }}
          >
            <p className="font-semibold" style={{ color: GREEN }}>
              {t("studyState")}
            </p>
            <p style={{ color: MUTED }}>
              {t("accumulated")}:{" "}
              <span className="font-mono font-bold" style={{ color: PRIMARY }}>{studyTrials} trials</span>
              {studyBest != null && (
                <> · {t("bestSharpe")}:{" "}
                  <span className="font-mono font-bold" style={{ color: GREEN }}>{studyBest.toFixed(4)}</span>
                </>
              )}
            </p>
          </div>
        )}

        {/* ── Active job: progress ─────────────────────────────────────── */}
        {isActive && status && (
          <div className="space-y-2 rounded-lg border p-4" style={{ borderColor: BORDER }}>
            <div className="flex justify-between text-xs" style={{ color: MUTED }}>
              <span>
                {t("sessionProgress", { done: sessionDone, total: nTrials })}
                {" · "}
                {t("studyTotal", { n: status.n_trials_done })}
              </span>
              <span>{pct}%</span>
            </div>
            {/* Progress bar */}
            <div className="h-2 rounded-full overflow-hidden" style={{ background: `${ACCENT}33` }}>
              <div
                className="h-full rounded-full transition-all"
                style={{ width: `${pct}%`, background: ACCENT }}
              />
            </div>
            {/* Sharpe + timing */}
            <div className="flex justify-between text-xs" style={{ color: MUTED }}>
              <span>
                {t("bestSharpe")}:{" "}
                <span className="font-mono" style={{ color: PRIMARY }}>
                  {status.best_sharpe != null ? status.best_sharpe.toFixed(4) : "—"}
                </span>
              </span>
              <span>
                {t("elapsed")} {fmtDuration(status.elapsed_sec)} · {t("remaining")} {fmtDuration(status.estimated_remaining_sec)}
              </span>
            </div>
            <button
              onClick={() => cancelMut.mutate()}
              disabled={cancelMut.isPending}
              className="mt-1 w-full rounded border py-1.5 text-xs font-semibold uppercase tracking-widest hover:opacity-80 disabled:opacity-40"
              style={{ borderColor: BORDER, color: MUTED }}
            >
              {t("cancel")}
            </button>
          </div>
        )}

        {/* ── Terminal state: done/failed/timeout ──────────────────────── */}
        {!isActive && currentStatus && currentStatus !== null && (
          <div
            className="rounded-lg border px-4 py-3 text-xs space-y-1"
            style={{
              borderColor: BORDER,
              background: currentStatus === "done" ? "rgba(16,185,129,0.06)"
                        : currentStatus === "cancelled" ? undefined
                        : "rgba(239,68,68,0.06)",
            }}
          >
            {currentStatus === "done" && (
              <p style={{ color: GREEN }}>{t("doneHint")}</p>
            )}
            {currentStatus === "failed" && status?.error_message && (
              <p style={{ color: RED }}>{status.error_message.slice(0, 120)}</p>
            )}
            {currentStatus === "timeout" && (
              <p style={{ color: AMBER }}>{t("timeoutHint")}</p>
            )}
          </div>
        )}

        {/* ── Aún no se sabe (refresh silencioso en vuelo): ni error ni
               "inicia sesión" — un skeleton, para no mentir en la ventana
               de loading. ──────────────────────────────────────────────── */}
        {authStatus === "loading" && (
          <div
            className="rounded-lg border p-4 animate-pulse h-24"
            style={{ borderColor: BORDER }}
          />
        )}

        {/* ── Sin sesión: invitación a iniciar sesión en vez de chart/error ── */}
        {authStatus === "anonymous" && (
          <div
            className="rounded-lg border px-4 py-3 text-xs"
            style={{ borderColor: BORDER, background: "rgba(59,130,246,0.06)" }}
          >
            <p style={{ color: MUTED }}>
              {t("loginRequired")}{" "}
              <Link
                href={loginHref}
                className="font-semibold hover:underline"
                style={{ color: ACCENT }}
              >
                {tAuth("loginCta")}
              </Link>
            </p>
          </div>
        )}

        {authStatus === "authenticated" && (
          <>
            {/* ── Launch / add-more controls (not shown while active) ────── */}
            {!isActive && (
              <div className="space-y-3">
                {/* n_trials selector */}
                <div className="flex items-center gap-3 flex-wrap">
                  <span className="text-xs font-semibold uppercase tracking-widest" style={{ color: MUTED }}>
                    {t("nTrialsLabel")}
                  </span>
                  <div className="flex rounded-md overflow-hidden border" style={{ borderColor: BORDER }}>
                    {N_TRIALS_OPTIONS.map((n) => (
                      <button
                        key={n}
                        onClick={() => setNTrials(n)}
                        className={`px-3 py-1.5 text-xs font-mono font-semibold transition-colors ${
                          nTrials === n ? "text-[#080c10]" : "hover:opacity-80"
                        }`}
                        style={{
                          background: nTrials === n ? ACCENT : undefined,
                          color:      nTrials === n ? "#080c10" : PRIMARY,
                        }}
                      >
                        {n}
                      </button>
                    ))}
                  </div>
                  <span className="text-[10px]" style={{ color: MUTED }}>{t("recommended50")}</span>
                </div>

                {/* Launch button */}
                <div className="flex gap-2 flex-wrap">
                  <button
                    onClick={handleLaunch}
                    disabled={launchMut.isPending}
                    className="flex-1 rounded py-2 text-sm font-semibold uppercase tracking-widest hover:opacity-80 disabled:opacity-40"
                    style={{ background: ACCENT, color: "#080c10" }}
                  >
                    {launchMut.isPending
                      ? t("launching")
                      : hasStudy
                        ? t("addTrials", { n: nTrials })
                        : t("launch", { n: nTrials })}
                  </button>

                  {/* "Start from scratch" — only if study exists */}
                  {hasStudy && (
                    <button
                      onClick={() => setConfirmOpen(true)}
                      disabled={isActive}
                      className="rounded px-3 py-2 text-xs font-semibold border hover:opacity-80 disabled:opacity-40"
                      style={{ borderColor: BORDER, color: MUTED }}
                      title={t("restartTitle")}
                    >
                      ↻ {t("restart")}
                    </button>
                  )}
                </div>

                {launchMut.isError && !isEmailNotVerified(launchMut.error) && (
                  <p className="text-xs" style={{ color: RED }}>
                    {launchMut.error instanceof Error
                      ? launchMut.error.message
                      : t("launchError")}
                  </p>
                )}

                {showLoginHint && !isAuthed && (
                  <p className="text-xs" style={{ color: MUTED }}>
                    {tAuth("optimizeMsg")}{" "}
                    <Link
                      href={loginHref}
                      className="font-semibold hover:underline"
                      style={{ color: ACCENT }}
                    >
                      {tAuth("loginCta")}
                    </Link>
                  </p>
                )}

                {showVerifyHint && isUnverified && (
                  <p className="text-xs" style={{ color: MUTED }}>
                    {tAuth("emailVerificationMsg")}{" "}
                    <Link
                      href={verifyHref}
                      className="font-semibold hover:underline"
                      style={{ color: ACCENT }}
                    >
                      {tAuth("verifyEmailCta")}
                    </Link>
                  </p>
                )}
              </div>
            )}

            {/* ── Best hyperparams ─────────────────────────────────────── */}
            <HyperparamsDisplay
              data={bestParamsQ.data}
              isLoading={bestParamsQ.isLoading}
              modelName={modelName}
            />

            {/* ── Convergence chart ────────────────────────────────────── */}
            {trialQ.data && trialQ.data.trials.length >= 3 && (
              <div className="space-y-3">
                <h4 className="text-xs font-display font-semibold uppercase tracking-widest" style={{ color: MUTED }}>
                  {t("convergenceTitle")}
                </h4>
                <OptunaConvergenceChart
                  trials={trialQ.data.trials}
                  studyName={trialQ.data.study_name}
                />
              </div>
            )}
          </>
        )}
      </div>
    </>
  );
}

OptimizationPanel.displayName = "OptimizationPanel";
