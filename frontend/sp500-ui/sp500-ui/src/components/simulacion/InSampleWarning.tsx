"use client";

import { useTranslations, useLocale } from "next-intl";

interface Props {
  strategyName: string;
  /** ISO 8601 timestamp del último entrenamiento del modelo, si el backend lo expone. */
  modelTrainedAt?: string | null;
}

function formatTrainedAt(iso: string, locale: string): string | null {
  const d = new Date(iso);
  if (Number.isNaN(d.getTime())) return null;
  return new Intl.DateTimeFormat(locale, { dateStyle: "long" }).format(d);
}

/**
 * Aviso de "dentro de muestra" para strategy_name="model_signal": el modelo
 * se entrena con TODO el histórico disponible, así que cualquier fecha
 * simulada anterior al entrenamiento es evaluación in-sample y sobrestima
 * el resultado real. Con fecha exacta si el backend expone
 * model_trained_at; si no, un texto genérico equivalente.
 */
export function InSampleWarning({ strategyName, modelTrainedAt }: Props) {
  const t = useTranslations("simulacion");
  const locale = useLocale();

  if (strategyName !== "model_signal") return null;

  const formatted = modelTrainedAt ? formatTrainedAt(modelTrainedAt, locale) : null;
  const message = formatted
    ? t("inSampleWarningDated", { date: formatted })
    : t("inSampleWarningGeneric");

  return (
    <div className="flex items-start gap-2 px-3 py-2 rounded-md bg-amber-500/10 border border-amber-500/30 text-amber-400 text-xs font-ui">
      <span className="mt-0.5 shrink-0">⚠</span>
      <span>{message}</span>
    </div>
  );
}

InSampleWarning.displayName = "InSampleWarning";
