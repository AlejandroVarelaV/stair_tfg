"use client";

/**
 * HyperparamsDisplay — card colapsable con los mejores hiperparámetros Optuna.
 *
 * Muestra los best_params del estudio en un formato legible con botón de
 * copia al portapapeles. Visible solo cuando existe un estudio con trials.
 */

import { useState } from "react";
import { useTranslations } from "next-intl";
import type { StudyBestParamsResponse } from "@/lib/api/types";

interface Props {
  data:         StudyBestParamsResponse | null | undefined;
  isLoading:    boolean;
  modelName:    string;
}

const NUM_FMT = (v: number) => {
  if (Number.isInteger(v)) return String(v);
  if (Math.abs(v) < 0.001 || Math.abs(v) >= 1000) return v.toExponential(3);
  return v.toPrecision(4);
};

function fmtValue(v: unknown): string {
  if (v === null || v === undefined) return "—";
  if (typeof v === "number") return NUM_FMT(v);
  return String(v);
}

export function HyperparamsDisplay({ data, isLoading, modelName }: Props) {
  const t = useTranslations("modelos.optuna");
  const [open, setOpen]       = useState(true);
  const [copied, setCopied]   = useState(false);

  if (isLoading) {
    return (
      <div className="rounded-lg border p-4 animate-pulse h-32" style={{ borderColor: "var(--border)" }} />
    );
  }

  if (!data) {
    return (
      <div
        className="rounded-lg border px-4 py-3 text-xs"
        style={{ borderColor: "var(--border)", color: "var(--text-muted)" }}
      >
        {t("noParams", { model: modelName })}
      </div>
    );
  }

  function handleCopy() {
    const text = JSON.stringify(data!.params, null, 2);
    navigator.clipboard.writeText(text).then(() => {
      setCopied(true);
      setTimeout(() => setCopied(false), 2000);
    });
  }

  const entries = Object.entries(data.params);

  return (
    <div
      className="rounded-lg border"
      style={{ borderColor: "var(--border)", background: "var(--bg-card)" }}
    >
      {/* Header colapsable */}
      <button
        onClick={() => setOpen((v) => !v)}
        className="w-full flex items-center justify-between px-4 py-3 text-left"
      >
        <div className="flex items-center gap-2">
          <span className="text-xs font-display font-semibold uppercase tracking-widest" style={{ color: "var(--text-muted)" }}>
            {open ? "▼" : "▶"} {t("bestParamsTitle")}
          </span>
          <span
            className="text-[9px] uppercase tracking-widest px-1.5 py-0.5 rounded font-bold"
            style={{ background: "rgba(16,185,129,0.15)", color: "#10b981" }}
          >
            {data.n_trials} trials · Sharpe {data.best_value.toFixed(4)}
          </span>
        </div>
        <span className="text-[10px]" style={{ color: "var(--text-muted)" }}>
          {data.study_name}
        </span>
      </button>

      {open && (
        <div className="px-4 pb-4 space-y-3">
          {/* Parámetros */}
          <dl className="grid grid-cols-2 gap-x-6 gap-y-1.5 text-xs">
            {entries.map(([k, v]) => (
              <div key={k} className="flex justify-between gap-2">
                <dt className="font-mono truncate" style={{ color: "var(--text-muted)" }}>{k}</dt>
                <dd className="font-mono font-bold" style={{ color: "var(--text-primary)" }}>
                  {fmtValue(v)}
                </dd>
              </div>
            ))}
          </dl>

          {/* Copy button */}
          <button
            onClick={handleCopy}
            className="text-[10px] uppercase tracking-widest font-semibold px-3 py-1.5 rounded border transition-colors hover:opacity-80"
            style={{
              borderColor: "var(--border)",
              color: copied ? "#10b981" : "var(--text-muted)",
            }}
          >
            {copied ? "✓ Copiado" : "📋 Copiar JSON"}
          </button>
        </div>
      )}
    </div>
  );
}

HyperparamsDisplay.displayName = "HyperparamsDisplay";
