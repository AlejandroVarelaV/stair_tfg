"use client";

import { useMemo } from "react";
import { CentralBubble } from "./CentralBubble";
import { SatelliteBubble } from "./SatelliteBubble";
import {
  usePrices,
  useSentiment,
  useModelsPerformance,
} from "@/lib/api/hooks";
import { tradingDaysWindowISO } from "@/lib/utils/date-window";
import { Skeleton, ErrorState } from "@/components/common";
import { useTranslations, useLocale } from "next-intl";
import Link from "next/link";

const CENTRAL_DIAMETER = 160;
const SAT_DIAMETER = 90;
const OVERLAP = 22;

const containerW = CENTRAL_DIAMETER + 2 * (SAT_DIAMETER - OVERLAP);
const containerH = CENTRAL_DIAMETER + 2 * (SAT_DIAMETER - OVERLAP);
const cx = containerW / 2 - 18;
const cy = containerH / 2;

const baseOffset = CENTRAL_DIAMETER / 2 + SAT_DIAMETER / 2 - OVERLAP;

const offsets = {
  nw: { dx: -baseOffset * 0.75, dy: -baseOffset * 0.75 },
  ne: { dx:  baseOffset * 0.75, dy: -baseOffset * 0.75 },
  sw: { dx: -baseOffset * 0.75, dy:  baseOffset * 0.75 },
  se: { dx:  baseOffset * 0.75, dy:  baseOffset * 0.75 },
};

function place(offset: { dx: number; dy: number }): React.CSSProperties {
  return {
    position: "absolute",
    left: cx + offset.dx - SAT_DIAMETER / 2,
    top: cy + offset.dy - SAT_DIAMETER / 2,
  };
}

interface Props {
  ticker: string;
}

export function MarketCluster({ ticker }: Props) {
  const t = useTranslations("actualidad");
  const locale = useLocale();
  const window22 = useMemo(() => tradingDaysWindowISO(22), []);

  const prices = usePrices({
    ticker,
    granularity: "daily",
    start: window22.start,
    end: window22.end,
  });

  const sentiment = useSentiment({
    ticker,
    start: window22.start,
    end: window22.end,
  });
  const performance = useModelsPerformance();

  const isLoading =
    prices.isLoading || sentiment.isLoading || performance.isLoading;
  const isError = prices.isError;

  const derived = useMemo(() => {
    const bars = prices.data?.bars ?? [];
    if (bars.length < 2) return null;
    const sorted = [...bars].sort((a, b) => a.date.localeCompare(b.date));
    const last = sorted[sorted.length - 1];
    const prev = sorted[sorted.length - 2];
    const dayChange = ((last.close - prev.close) / prev.close) * 100;
    const monthFirst = sorted[0];
    const monthReturn =
      ((last.close - monthFirst.close) / monthFirst.close) * 100;
    return {
      last,
      dayChange,
      monthReturn,
      series: sorted.map((p) => p.close),
    };
  }, [prices.data]);

  const bestModel = useMemo(() => {
    if (!performance.data?.best_model) return null;
    const name = performance.data.best_model;
    const detail = performance.data.models.find((m) => m.model_name === name);
    return {
      name,
      horizon: performance.data.horizon,
      dirAcc: detail?.directional_acc ?? null,
      rmse: detail?.oos_metrics?.rmse ?? null,
    };
  }, [performance.data]);

  const sentimentLabel = useMemo(() => {
    const series = sentiment.data?.series ?? [];
    if (series.length === 0) return null;
    const sortedAsc = [...series].sort((a, b) => a.date.localeCompare(b.date));
    const lastValid = [...sortedAsc].reverse().find(
      (p) => p.vix_sentiment_score !== null && p.vix_sentiment_score !== undefined
    );
    if (!lastValid) return null;
    const score = lastValid.vix_sentiment_score;
    if (score > 0.5)  return { key: "veryPositive", color: "var(--success)" };
    if (score > 0)    return { key: "positive",     color: "var(--success)" };
    if (score >= -0.5) return { key: "neutral",     color: "var(--text-muted)" };
    if (score >= -1.5) return { key: "negative",    color: "var(--danger)" };
    return               { key: "veryNegative",     color: "var(--danger)" };
  }, [sentiment.data]);

  const volatility = useMemo(() => {
    const bars = prices.data?.bars ?? [];
    if (bars.length < 5) return null;
    const sorted = [...bars].sort((a, b) => a.date.localeCompare(b.date));
    const returns: number[] = [];
    for (let i = 1; i < sorted.length; i++) {
      returns.push(
        (sorted[i].close - sorted[i - 1].close) / sorted[i - 1].close
      );
    }
    const mean = returns.reduce((a, b) => a + b, 0) / returns.length;
    const variance =
      returns.reduce((a, b) => a + (b - mean) ** 2, 0) / returns.length;
    return Math.sqrt(variance) * Math.sqrt(252) * 100;
  }, [prices.data]);

  if (isLoading) {
    return (
      <div className="flex items-center justify-center w-full h-[640px]">
        <Skeleton
          variant="circle"
          width={CENTRAL_DIAMETER}
          height={CENTRAL_DIAMETER}
        />
      </div>
    );
  }

  if (isError || !derived) {
    return (
      <ErrorState
        title={t("error.title")}
        description={t("error.description")}
        onRetry={() => {
          prices.refetch();
          sentiment.refetch();
          performance.refetch();
        }}
      />
    );
  }

  return (
    <div
      className="relative"
      style={{ width: containerW, height: containerH }}
    >
      {/* Central — SPY */}
      <div
        style={{
          position: "absolute",
          left: cx - CENTRAL_DIAMETER / 2,
          top: cy - CENTRAL_DIAMETER / 2,
        }}
      >
        <CentralBubble
          ticker={ticker}
          price={derived.last.close}
          dayChange={derived.dayChange}
          series={derived.series}
          diameter={CENTRAL_DIAMETER}
        />
      </div>

      {/* NW — Sentimiento */}
      <div style={place(offsets.nw)}>
        <SatelliteBubble
          label={t("satellite.sentiment")}
          value={
            sentimentLabel ? t(`sentiment.${sentimentLabel.key}`) : "—"
          }
          valueColor={sentimentLabel?.color}
          tooltipKey="sentiment"
          diameter={SAT_DIAMETER}
        />
      </div>

      {/* NE — Mejor modelo (clicable) */}
      <div style={place(offsets.ne)}>
        {bestModel ? (
          <Link href={`/${locale}/modelos/${bestModel.name}`}>
            <SatelliteBubble
              label={t("satellite.bestModel")}
              value={bestModel.name}
              subValue={
                bestModel.dirAcc !== null
                  ? `${(bestModel.dirAcc * 100).toFixed(1)}% acierto · h=${bestModel.horizon}`
                  : `h=${bestModel.horizon}`
              }
              tooltipKey="bestModel"
              clickable
              diameter={SAT_DIAMETER}
            />
          </Link>
        ) : (
          <SatelliteBubble
            label={t("satellite.bestModel")}
            value="—"
            tooltipKey="bestModel"
            diameter={SAT_DIAMETER}
          />
        )}
      </div>

      {/* SW — Retorno 30d */}
      <div style={place(offsets.sw)}>
        <SatelliteBubble
          label={t("satellite.return30d")}
          value={`${derived.monthReturn >= 0 ? "+" : ""}${derived.monthReturn.toFixed(2)}%`}
          valueColor={
            derived.monthReturn >= 0 ? "var(--success)" : "var(--danger)"
          }
          tooltipKey="return30d"
          diameter={SAT_DIAMETER}
        />
      </div>

      {/* SE — Volatilidad */}
      <div style={place(offsets.se)}>
        <SatelliteBubble
          label={t("satellite.volatility")}
          value={volatility !== null ? `${volatility.toFixed(1)}%` : "—"}
          subValue={t("satellite.volatilitySub")}
          tooltipKey="volatility"
          diameter={SAT_DIAMETER}
        />
      </div>
    </div>
  );
}

MarketCluster.displayName = "MarketCluster";
