"use client";

import { useTranslations } from "next-intl";
import { Card, LupaTooltip } from "@/components/common";
import type { ModelPerformanceItem } from "@/lib/api/types";
import { getHorizonState } from "@/lib/utils/horizon-state";

const LONG_HORIZON_WARNING_THRESHOLD = 21;

interface Props {
  horizon: 1 | 5 | 21;
  item: ModelPerformanceItem | null;
  bAndHSharpe: number | null;
  modelName: string;
}

interface MetricRow {
  label: string;
  value: string;
  lupaKey: string;
  refKey?: string;
}

const METRIC_REFS: Record<string, string> = {
  mcc:         "mcc",
  brier_score: "brier",
};

const REG_FORMATTERS: Record<string, (v: number) => string> = {
  directional_acc: (v) => (v * 100).toFixed(2) + "%",
  mae:             (v) => v.toFixed(5),
  rmse:            (v) => v.toFixed(5),
  r2:              (v) => v.toFixed(4),
};

const CLF_FORMATTERS: Record<string, (v: number) => string> = {
  directional_acc: (v) => (v * 100).toFixed(2) + "%",
  roc_auc:         (v) => (v * 100).toFixed(2) + "%",
  f1:              (v) => v.toFixed(4),
  mcc:             (v) => v.toFixed(4),
  brier_score:     (v) => v.toFixed(4),
};

function fmt(v: number | null | undefined, formatter: (v: number) => string): string {
  if (v === null || v === undefined || Number.isNaN(v)) return "—";
  return formatter(v);
}

function buildMetricRows(item: ModelPerformanceItem, dirAccLabel: string): MetricRow[] {
  const m  = item.oos_metrics as unknown as Record<string, number | null | undefined>;
  const da = item.directional_acc;

  if (item.task_type === "classification") {
    return [
      { label: dirAccLabel, value: fmt(da,           CLF_FORMATTERS.directional_acc), lupaKey: "directionalAcc"                                     },
      { label: "AUC-ROC",  value: fmt(m.roc_auc,    CLF_FORMATTERS.roc_auc),         lupaKey: "roc_auc"                                            },
      { label: "F1",       value: fmt(m.f1,          CLF_FORMATTERS.f1),              lupaKey: "f1"                                                 },
      { label: "MCC",      value: fmt(m.mcc,         CLF_FORMATTERS.mcc),             lupaKey: "mcc",         refKey: METRIC_REFS.mcc               },
      { label: "Brier",    value: fmt(m.brier_score, CLF_FORMATTERS.brier_score),     lupaKey: "brier_score", refKey: METRIC_REFS.brier_score        },
    ];
  }

  return [
    { label: dirAccLabel, value: fmt(da,       REG_FORMATTERS.directional_acc), lupaKey: "directionalAcc" },
    { label: "MAE",       value: fmt(m.mae,    REG_FORMATTERS.mae),             lupaKey: "mae"            },
    { label: "RMSE",      value: fmt(m.rmse,   REG_FORMATTERS.rmse),            lupaKey: "rmse"           },
    { label: "R²",        value: fmt(m.r2,     REG_FORMATTERS.r2),              lupaKey: "r2"             },
  ];
}

export function HorizonCard({ horizon, item, bAndHSharpe, modelName }: Props) {
  const t           = useTranslations("modelos.horizon");
  const tBadges     = useTranslations("modelos.badges");
  const tLupa       = useTranslations("lupa.modelos.metrics");
  const tLupaH      = useTranslations("lupa.modelos.horizon");
  const tLupaBadges = useTranslations("lupa.modelos.badges");

  if (!item) {
    return (
      <Card padding="md" className="opacity-60">
        <p className="text-xs uppercase tracking-widest text-[var(--text-muted)] mb-3 font-display font-semibold">
          {t("titleLong", { h: horizon })}
        </p>
        <p className="text-sm text-[var(--text-muted)]">{t("notTrained")}</p>
      </Card>
    );
  }

  const m = item.oos_metrics as unknown as Record<string, number | null | undefined>;
  const sharpeOos   = m.sharpe_ratio_oos ?? null;
  const sharpeOosFmt = sharpeOos != null ? sharpeOos.toFixed(3) : "—";
  const trainedDate  = item.trained_at.slice(0, 10);
  const rows         = buildMetricRows(item, t("dirAcc"));
  const showLongHorizonWarning = horizon >= LONG_HORIZON_WARNING_THRESHOLD;
  const isBenchmark  = modelName === "baseline_mean";

  // §4.5 badges — per-horizon state
  const hState       = getHorizonState(item);
  const showDegenerate = hState === "degenerate";
  const showLowSignal  = hState === "low_signal";
  const showHpo        = !showDegenerate && item.run_tag === "hpo";
  const showBase       = !showDegenerate && item.run_tag !== "hpo";
  const showCalibrated = !showDegenerate && item.is_calibrated === true;
  const hasBadges      = showDegenerate || showLowSignal || showHpo || showBase || showCalibrated;

  // §4.4 calibration section
  const brierRaw = m.brier_score_raw;
  const brierCal = m.brier_score_calibrated;
  // Probabilidad constante (is_degenerate) → calibración no produce señal real;
  // badge Calibrado ya suprimido por §5.2 → la sección también se oculta.
  const showCalibSection =
    item.is_calibrated === true &&
    item.task_type === "classification" &&
    item.is_degenerate !== true &&
    brierRaw != null &&
    brierCal != null;

  return (
    <Card padding="md">
      {/* ── Card header: título + badges ──────────────────────────── */}
      <div className="flex items-baseline justify-between mb-3">
        <div className="flex items-center gap-1">
          <p className="text-xs uppercase tracking-widest text-[var(--text-muted)] font-display font-semibold">
            {t("titleLong", { h: horizon })}
          </p>
          {showLongHorizonWarning && (
            <LupaTooltip explanation={tLupa("longHorizonWarning")}>
              <span
                className="cursor-help text-[11px] leading-none"
                role="img"
                aria-label={tLupa("longHorizonWarningLabel")}
              >
                ⚠
              </span>
            </LupaTooltip>
          )}
        </div>
        <span className="text-[10px] uppercase tracking-wider px-2 py-0.5 rounded-full bg-[var(--accent)]/15 text-[var(--accent)]">
          h={horizon}
        </span>
      </div>

      {/* §4.5 — badge row per-horizonte */}
      {hasBadges && (
        <div className="flex flex-wrap gap-1 mb-3">
          {showDegenerate && (
            <LupaTooltip explanation={tLupaBadges("degenerate")}>
              <span className="text-[9px] font-bold uppercase tracking-wide px-1.5 py-0.5 rounded cursor-help"
                style={{ background: "rgba(239,68,68,0.15)", color: "#991b1b" }}>
                {tBadges("degenerate")}
              </span>
            </LupaTooltip>
          )}
          {showLowSignal && (
            <LupaTooltip explanation={tLupaBadges("lowSignal")}>
              <span className="text-[9px] font-bold uppercase tracking-wide px-1.5 py-0.5 rounded cursor-help"
                style={{ background: "rgba(245,158,11,0.18)", color: "#92400e" }}>
                {tBadges("lowSignal")}
              </span>
            </LupaTooltip>
          )}
          {showHpo && (
            <LupaTooltip explanation={tLupaBadges("hpo")}>
              <span className="text-[9px] font-bold uppercase tracking-wide px-1.5 py-0.5 rounded cursor-help"
                style={{ background: "rgba(99,102,241,0.15)", color: "#4338ca" }}>
                {tBadges("hpo")}
              </span>
            </LupaTooltip>
          )}
          {showBase && (
            <LupaTooltip explanation={tLupaBadges("base")}>
              <span className="text-[9px] font-bold uppercase tracking-wide px-1.5 py-0.5 rounded cursor-help"
                style={{ background: "rgba(26,26,26,0.08)", color: "rgba(26,26,26,0.6)" }}>
                {tBadges("base")}
              </span>
            </LupaTooltip>
          )}
          {showCalibrated && (
            <LupaTooltip explanation={tLupaBadges("calibrated")}>
              <span className="text-[9px] font-bold uppercase tracking-wide px-1.5 py-0.5 rounded cursor-help"
                style={{ background: "rgba(16,185,129,0.15)", color: "#0a6e54" }}>
                {tBadges("calibrated")}
              </span>
            </LupaTooltip>
          )}
        </div>
      )}

      {/* §4.1 — Big number: Sharpe OOS */}
      <LupaTooltip explanation={tLupa("sharpe_ratio_oos")}>
        <div className="mb-2">
          <p className="font-mono font-bold text-3xl text-[var(--text-primary)]">{sharpeOosFmt}</p>
          <p className="text-xs text-[var(--text-muted)] mt-0.5">{t("sharpeOos")}</p>
        </div>
      </LupaTooltip>

      {/* §4.2 — Fila B&H (omitida para baseline_mean) */}
      {!isBenchmark && (
        <LupaTooltip explanation={tLupaH("bAndH")}>
          <div className="flex justify-between text-xs mb-4 cursor-help">
            <span className="text-[var(--text-muted)] font-mono">{t("bAndH")}</span>
            <span className="font-mono text-[var(--text-muted)]">
              {bAndHSharpe != null ? bAndHSharpe.toFixed(3) : "—"}
            </span>
          </div>
        </LupaTooltip>
      )}
      {isBenchmark && <div className="mb-4" />}

      {/* §4.3 — Filas secundarias */}
      <dl className="space-y-1.5 text-xs">
        {rows.map((row) => (
          <Metric key={row.label} label={row.label} value={row.value} explanation={tLupa(row.lupaKey)} refKey={row.refKey} />
        ))}
      </dl>

      {/* §4.4 — Sección de calibración (solo clasificadores calibrados) */}
      {showCalibSection && (
        <div className="mt-4 pt-3 border-t border-[var(--border)] space-y-1 text-xs">
          <p className="text-[var(--text-muted)] uppercase tracking-widest font-display font-semibold text-[10px] mb-1.5">
            {t("calibration")}
          </p>
          <div className="flex justify-between">
            <span className="text-[var(--text-muted)] font-mono">{t("brierRaw")}</span>
            <span className="font-mono text-[var(--text-primary)]">{(brierRaw as number).toFixed(4)}</span>
          </div>
          <div className="flex justify-between">
            <span className="text-[var(--text-muted)] font-mono">{t("brierCalibrated")}</span>
            <span className="font-mono text-[var(--text-primary)]">{(brierCal as number).toFixed(4)}</span>
          </div>
          <div className="flex justify-between font-semibold">
            <span className="text-[var(--text-muted)] font-mono">{t("brierDelta")}</span>
            <span className="font-mono" style={{ color: (brierCal as number) < (brierRaw as number) ? "#0a6e54" : "#991b1b" }}>
              {((brierCal as number) - (brierRaw as number) >= 0 ? "+" : "")}
              {((brierCal as number) - (brierRaw as number)).toFixed(4)}
            </span>
          </div>
        </div>
      )}

      {/* Footer: trained_at + n_train_samples */}
      <div className="border-t border-[var(--border)] mt-4 pt-3 space-y-1 text-xs text-[var(--text-muted)]">
        <p>
          {t("trainedAt")}: <span className="font-mono">{trainedDate}</span>
        </p>
        <p>
          {t("trainSamples")}: <span className="font-mono">{item.n_train_samples}</span>
        </p>
      </div>
    </Card>
  );
}

function Metric({ label, value, explanation, refKey }: { label: string; value: string; explanation: string; refKey?: string }) {
  return (
    <LupaTooltip explanation={explanation} refKey={refKey}>
      <div className="flex justify-between">
        <dt className="text-[var(--text-muted)] font-mono">{label}</dt>
        <dd className="font-mono text-[var(--text-primary)]">{value}</dd>
      </div>
    </LupaTooltip>
  );
}

HorizonCard.displayName = "HorizonCard";
