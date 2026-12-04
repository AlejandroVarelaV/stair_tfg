"use client";

import { useTranslations, useLocale } from "next-intl";
import { formatISODateLong } from "@/lib/utils/date-window";

interface Props {
  /** Fechas pedidas por el usuario (YYYY-MM-DD). */
  requestedStartDate?: string | null;
  requestedEndDate?: string | null;
  /** Fechas realmente simuladas según el backend (BacktestResponse.start_date/end_date). */
  actualStartDate?: string | null;
  actualEndDate?: string | null;
}

/**
 * Holgura entre la fecha pedida y la simulada antes de avisar. Si el usuario
 * empieza o termina en fin de semana o festivo, el backend usa la sesión más
 * cercana y eso no es falta de datos; el cierre más largo del histórico
 * (11-S de 2001) dejó 6 días naturales sin sesión.
 */
const MARKET_CLOSURE_TOLERANCE_DAYS = 7;

const DAY_MS = 24 * 60 * 60 * 1000;

function isoToUtcMs(iso: string): number {
  return new Date(iso.slice(0, 10) + "T00:00:00Z").getTime();
}

/** true si `later` cae más de la holgura después de `earlier`. */
function beyondTolerance(earlier: string, later: string): boolean {
  const gap = isoToUtcMs(later) - isoToUtcMs(earlier);
  return Number.isFinite(gap) && gap > MARKET_CLOSURE_TOLERANCE_DAYS * DAY_MS;
}

/**
 * Aviso cuando el periodo simulado es más corto que el pedido: el backend no
 * falla si el rango pedido se sale de los datos disponibles, sino que lo
 * recorta a la primera/última fecha con datos, y sin este aviso el usuario
 * vería resultados de un periodo distinto al que pidió. Si se recortan los
 * dos extremos se muestra un único mensaje con el periodo real completo.
 */
export function DataRangeNotice({
  requestedStartDate,
  requestedEndDate,
  actualStartDate,
  actualEndDate,
}: Props) {
  const t = useTranslations("simulacion");
  const locale = useLocale();

  const startClipped = !!requestedStartDate && !!actualStartDate
    && beyondTolerance(requestedStartDate, actualStartDate);
  const endClipped = !!requestedEndDate && !!actualEndDate
    && beyondTolerance(actualEndDate, requestedEndDate);

  if (!startClipped && !endClipped) return null;

  const fmt = (iso: string) => formatISODateLong(iso, locale);
  const message = startClipped && endClipped
    ? t("dataRangeNotice", {
        requestedStart: fmt(requestedStartDate!),
        requestedEnd:   fmt(requestedEndDate!),
        actualStart:    fmt(actualStartDate!),
        actualEnd:      fmt(actualEndDate!),
      })
    : startClipped
      ? t("dataStartNotice", { requested: fmt(requestedStartDate!), actual: fmt(actualStartDate!) })
      : t("dataEndNotice",   { requested: fmt(requestedEndDate!),   actual: fmt(actualEndDate!) });

  return (
    <div className="flex items-start gap-2 px-3 py-2 rounded-md bg-amber-500/10 border border-amber-500/30 text-amber-400 text-xs font-ui">
      <span className="mt-0.5 shrink-0">⚠</span>
      <span>{message}</span>
    </div>
  );
}

DataRangeNotice.displayName = "DataRangeNotice";
