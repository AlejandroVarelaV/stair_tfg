"use client";

import { useId } from "react";
import { useTranslations } from "next-intl";
import { Info } from "lucide-react";
import { LupaTooltip } from "@/components/common";
import { validHorizons } from "@/lib/utils/valid-horizons";

type Granularity = "daily" | "weekly" | "monthly";

interface Props {
  granularity: Granularity;
  horizon: number;
  onChange: (horizon: 1 | 5 | 21) => void;
}

/**
 * Elige el MODELO por el horizonte al que fue entrenado, no cuántos pasos se
 * dibujan: hay un modelo desplegado por cada h ∈ {1, 5, 21} y cada uno predice
 * un único valor, el log-retorno acumulado de los próximos h periodos de la
 * granularidad. Por eso la etiqueta de cada opción lleva la unidad de la
 * granularidad (5 en semanal son 5 semanas, no 5 días).
 */
export function ModelHorizonSelector({ granularity, horizon, onChange }: Props) {
  const t = useTranslations("predecir.horizonSelector");
  const labelId = useId();

  return (
    <div>
      <div className="flex items-center gap-1.5 mb-1.5">
        <span
          id={labelId}
          className="text-[11px] uppercase tracking-widest text-[var(--text-muted)] font-display font-semibold"
        >
          {t("label")}
        </span>
        <LupaTooltip explanation={t("tooltip")} alwaysVisible>
          <button
            type="button"
            aria-label={t("tooltipAria")}
            className="text-[var(--text-muted)] hover:text-[var(--accent)]"
          >
            <Info size={12} aria-hidden="true" />
          </button>
        </LupaTooltip>
      </div>
      <div
        role="group"
        aria-labelledby={labelId}
        className="grid grid-cols-3 gap-1.5"
      >
        {validHorizons(granularity).map((h) => (
          <button
            key={h}
            type="button"
            aria-pressed={horizon === h}
            onClick={() => onChange(h)}
            className={`px-2 py-1.5 rounded-md text-xs font-display font-semibold transition-colors ${
              horizon === h
                ? "bg-[var(--accent)] text-[#080c10]"
                : "border border-[var(--border)] text-[var(--text-primary)]/75 hover:border-[var(--accent)]"
            }`}
          >
            {t(`option.${granularity}`, { n: h })}
          </button>
        ))}
      </div>
    </div>
  );
}

ModelHorizonSelector.displayName = "ModelHorizonSelector";
