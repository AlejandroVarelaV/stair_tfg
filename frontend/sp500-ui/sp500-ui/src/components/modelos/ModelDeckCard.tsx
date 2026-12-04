"use client";

import { useTranslations } from "next-intl";
import { PlayingCard, LupaTooltip } from "@/components/common";
import { Crown } from "lucide-react";
import type { ModelInfo } from "@/lib/api/types";
import type { AggregatedModel } from "@/lib/utils/models-aggregate";
import { getHorizonState } from "@/lib/utils/horizon-state";

const MODEL_LUPA_REFS: Record<string, string> = {
  ridge:             "ridge",
  lasso:             "lasso",
  random_forest:     "random_forest",
  xgboost:           "xgboost",
  lstm:              "lstm",
  gru:               "gru",
  random_forest_clf: "random_forest",
  xgboost_clf:       "xgboost",
  stacking_clf:      "stacking",
  baseline_mean:     "emh",
};

interface Props {
  name: string;
  meta: ModelInfo | null;
  perf: AggregatedModel | null;
  isGlobalBest: boolean;
  bAndHSharpes: { h1?: number | null; h5?: number | null; h21?: number | null };
}

const INK       = "#1a1a1a";
const INK_MUTED = "rgba(26,26,26,0.75)";

const BADGE_STYLE: Record<"regression" | "classification", { bg: string; fg: string }> = {
  regression:     { bg: "rgba(16, 185, 129, 0.15)", fg: "#0a6e54" },
  classification: { bg: "rgba(168, 134, 32, 0.18)", fg: "#806010" },
};

// Guards !isFinite evitan Infinity/NaN cuando el valor es un centinela (-Infinity) del desempate.
// Exportado para reutilizar en §4/§6 (detalle de modelo).
export const TIEBREAKER_FORMATTERS: Record<string, (v: number) => string> = {
  mae:                  (v) => !isFinite(v) ? "—" : v.toFixed(5),
  rmse:                 (v) => !isFinite(v) ? "—" : v.toFixed(5),
  r2:                   (v) => !isFinite(v) ? "—" : v.toFixed(4),
  roc_auc:              (v) => !isFinite(v) ? "—" : (v * 100).toFixed(2) + "%",
  mcc:                  (v) => !isFinite(v) ? "—" : v.toFixed(4),
  brier_score:          (v) => !isFinite(v) ? "—" : v.toFixed(4),
  directional_accuracy: (v) => !isFinite(v) ? "—" : (v * 100).toFixed(2) + "%",
};

export function ModelDeckCard({ name, meta, perf, isGlobalBest, bAndHSharpes }: Props) {
  const t            = useTranslations("modelos");
  const tFamilies    = useTranslations("modelos.families");
  const tMetric      = useTranslations("modelos.metricNames");
  const tBadges      = useTranslations("modelos.badges");
  const tLupa        = useTranslations("lupa.modelos");
  const tLupaMetrics = useTranslations("lupa.modelos.metrics");
  const tLupaBadges  = useTranslations("lupa.modelos.badges");

  const horizons = [1, 5, 21] as const;

  const taskKey = (perf?.task_type === "classification" ? "classification" : "regression") as
    | "regression"
    | "classification";
  const badge = BADGE_STYLE[taskKey];

  // Flags header — "primera disponible entre h1/h5/h21" (§3.3 plan).
  // Solo run_tag + calibrado; degeneración se muestra por horizonte en el body (E3.1).
  const firstAvailable = perf?.byHorizon.h1 ?? perf?.byHorizon.h5 ?? perf?.byHorizon.h21 ?? null;
  const isCalibrated   = firstAvailable?.is_calibrated === true;
  const isHpo          = firstAvailable?.run_tag === "hpo";
  const isBase         = firstAvailable != null && firstAvailable.run_tag !== "hpo";

  // ── Header ────────────────────────────────────────────────────────────── //
  const header = (
    <div className="text-center relative">
      <span
        className="absolute -top-1 -right-1 text-[8px] uppercase tracking-widest font-display font-bold px-1.5 py-0.5 rounded"
        style={{ background: badge.bg, color: badge.fg }}
      >
        {t(`taskBadge.${taskKey}`)}
      </span>

      {isGlobalBest && (
        <Crown
          size={14}
          className="absolute -top-1 -left-1"
          style={{ color: "#c9a227" }}
          aria-label={t("globalBestLabel")}
        />
      )}

      <p className="text-[10px] uppercase tracking-[0.2em] mb-0.5" style={{ color: INK_MUTED }}>
        {t("modelLabel")}
      </p>
      <p className="font-display text-xl font-bold leading-tight" style={{ color: INK }}>
        {tFamilies(name)}
      </p>
      {meta?.class_name && (
        <p className="text-[10px] italic mt-0.5" style={{ color: INK_MUTED }}>
          {meta.class_name}
        </p>
      )}

      {/* Badge row — run_tag + calibrado (model-level). Degeneración → body per-horizonte (E3.1). */}
      {firstAvailable != null && (
        <div className="flex flex-wrap justify-center gap-1 mt-1.5">
          {isHpo && (
            <LupaTooltip explanation={tLupaBadges("hpo")}>
              <span className="text-[8px] font-bold uppercase tracking-wide px-1.5 py-0.5 rounded cursor-help"
                style={{ background: "rgba(99,102,241,0.15)", color: "#4338ca" }}>
                {tBadges("hpo")}
              </span>
            </LupaTooltip>
          )}
          {isBase && (
            <LupaTooltip explanation={tLupaBadges("base")}>
              <span className="text-[8px] font-bold uppercase tracking-wide px-1.5 py-0.5 rounded cursor-help"
                style={{ background: "rgba(26,26,26,0.08)", color: "rgba(26,26,26,0.6)" }}>
                {tBadges("base")}
              </span>
            </LupaTooltip>
          )}
          {isCalibrated && (
            <LupaTooltip explanation={tLupaBadges("calibrated")}>
              <span className="text-[8px] font-bold uppercase tracking-wide px-1.5 py-0.5 rounded cursor-help"
                style={{ background: "rgba(16,185,129,0.15)", color: "#0a6e54" }}>
                {tBadges("calibrated")}
              </span>
            </LupaTooltip>
          )}
        </div>
      )}
    </div>
  );

  // ── Body: Sharpe OOS table (modelo vs B&H) ────────────────────────────── //
  const body = (
    <div className="flex flex-col items-center gap-2 w-full">
      {/* Header row */}
      <div className="flex w-full text-[9px] uppercase tracking-wide font-semibold" style={{ color: INK_MUTED }}>
        <span className="w-10 flex-shrink-0" />
        <LupaTooltip explanation={tLupa("sharpeOos")}>
          <span className="flex-1 text-center cursor-help">{tMetric("sharpe_ratio_oos")}</span>
        </LupaTooltip>
        <span className="flex-1 text-center">{t("horizon.bAndH")}</span>
      </div>

      {/* One row per horizon. Chip de estado en sub-línea propia (E3.3):
          sin restricción de ancho → whitespace-nowrap garantiza una sola línea. */}
      {horizons.map((h) => {
        const key     = `h${h}` as "h1" | "h5" | "h21";
        const item    = perf?.byHorizon[key];
        const sharpe  = item?.oos_metrics.sharpe_ratio_oos ?? null;
        const bah     = bAndHSharpes[key] ?? null;
        const beats   = sharpe != null && bah != null && sharpe > bah;
        const isLong  = h === 21;
        const hState  = getHorizonState(item ?? null);
        const hasFlag = hState === "degenerate" || hState === "low_signal";

        return (
          <div key={h} className="flex flex-col w-full gap-0.5">
            {/* Fila principal: label | Sharpe | B&H */}
            <div
              className="flex items-center w-full rounded px-1 py-0.5"
              style={{
                background: beats ? "rgba(16, 185, 129, 0.10)" : undefined,
                border: `1px solid ${beats ? "rgba(16,185,129,0.30)" : "transparent"}`,
              }}
            >
              <span className="w-10 flex-shrink-0 text-[9px] uppercase tracking-wider font-bold flex items-center gap-0.5" style={{ color: INK_MUTED }}>
                h={h}
                {isLong && (
                  <LupaTooltip explanation={tLupaMetrics("longHorizonWarning")}>
                    <span
                      className="text-[10px] leading-none cursor-help"
                      role="img"
                      aria-label={tLupaMetrics("longHorizonWarningLabel")}
                    >
                      ⚠
                    </span>
                  </LupaTooltip>
                )}
              </span>
              <span
                className="flex-1 text-center font-mono font-bold"
                style={{ fontSize: "0.82rem", color: sharpe != null ? INK : INK_MUTED }}
              >
                {sharpe != null ? sharpe.toFixed(2) : "—"}
              </span>
              <span
                className="flex-1 text-center font-mono"
                style={{ fontSize: "0.82rem", color: bah != null ? INK_MUTED : "rgba(26,26,26,0.35)" }}
              >
                {bah != null ? bah.toFixed(2) : "—"}
              </span>
            </div>

            {/* Sub-línea de estado: sin restricción de ancho, siempre en una línea */}
            {hasFlag && (
              <div className="pl-1">
                {hState === "degenerate" && (
                  <LupaTooltip explanation={tLupaBadges("degenerate")}>
                    <span
                      className="text-[10px] font-bold px-1.5 py-0.5 rounded whitespace-nowrap cursor-help inline-block"
                      style={{ background: "rgba(239,68,68,0.15)", color: "#991b1b" }}
                    >
                      {tBadges("degenerate")}
                    </span>
                  </LupaTooltip>
                )}
                {hState === "low_signal" && (
                  <LupaTooltip explanation={tLupaBadges("lowSignal")}>
                    <span
                      className="text-[10px] font-bold px-1.5 py-0.5 rounded whitespace-nowrap cursor-help inline-block"
                      style={{ background: "rgba(245,158,11,0.18)", color: "#92400e" }}
                    >
                      {tBadges("lowSignal")}
                    </span>
                  </LupaTooltip>
                )}
              </div>
            )}
          </div>
        );
      })}

      {!perf && (
        <p className="text-sm" style={{ color: INK_MUTED }}>
          {t("noMetrics")}
        </p>
      )}
    </div>
  );

  // ── Footer: Sharpe OOS label ──────────────────────────────────────────── //
  const footer = (
    <div className="text-center">
      <p className="text-[10px] uppercase tracking-widest" style={{ color: INK_MUTED }}>
        {t("sharpeOosLabel")}
      </p>
      {/* Señal permanente de "pulsable" — visible también en táctil, sin hover. */}
      <span
        aria-hidden="true"
        className={
          "mt-2 inline-flex items-center gap-1 rounded-full border px-3 py-1 " +
          "text-[11px] font-display font-semibold uppercase tracking-wider " +
          "border-[#1a1a1a] text-[#1a1a1a] transition-colors duration-200 " +
          "group-hover:bg-[#1a1a1a] group-hover:text-[#f5f1e8]"
        }
      >
        {t("viewDetailCta")}
        <span className="transition-transform duration-200 group-hover:translate-x-0.5 motion-reduce:transform-none">
          →
        </span>
      </span>
    </div>
  );

  return (
    <LupaTooltip
      explanation={tLupa(`description.${name}`)}
      refKey={MODEL_LUPA_REFS[name]}
    >
      <PlayingCard header={header} body={body} footer={footer} />
    </LupaTooltip>
  );
}

ModelDeckCard.displayName = "ModelDeckCard";
