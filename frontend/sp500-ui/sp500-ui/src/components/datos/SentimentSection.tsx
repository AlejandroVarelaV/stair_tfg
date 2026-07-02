"use client";

import { useMemo } from "react";
import { useTranslations } from "next-intl";
import {
  LineChart,
  Line,
  XAxis,
  YAxis,
  Tooltip,
  ResponsiveContainer,
  ReferenceLine,
} from "recharts";
import { useSentiment, useConstituents } from "@/lib/api/hooks";
import { Card, Skeleton, ErrorState, EmptyState, LupaTooltip } from "@/components/common";
import { SectionAnchor } from "./SectionAnchor";
import { tradingDaysWindowISO } from "@/lib/utils/date-window";

interface Props {
  ticker: string;
}

export function SentimentSection({ ticker }: Props) {
  const t = useTranslations("datos.sentiment");
  const tLupa = useTranslations("lupa.datos.sentiment");

  const window6m = useMemo(() => tradingDaysWindowISO(126), []);
  const sentiment = useSentiment({
    ticker,
    start: window6m.start,
    end: window6m.end,
  });

  const series = useMemo(() => {
    const rows = sentiment.data?.series ?? [];
    return [...rows]
      .sort((a, b) => a.date.localeCompare(b.date))
      .filter(
        (r) => r.vix_sentiment_score !== null && r.vix_sentiment_score !== undefined
      )
      .map((r) => ({ date: r.date, vix: r.vix_sentiment_score as number }));
  }, [sentiment.data]);

  const distribution = useMemo(() => {
    const rows = sentiment.data?.series ?? [];
    const counters = { fear: 0, neutral: 0, greed: 0, unknown: 0 };
    for (const r of rows) {
      const k = r.vix_sentiment as keyof typeof counters | null;
      if (k && k in counters) counters[k]++;
      else counters.unknown++;
    }
    const total = rows.length || 1;
    return {
      fear: (counters.fear / total) * 100,
      neutral: (counters.neutral / total) * 100,
      greed: (counters.greed / total) * 100,
    };
  }, [sentiment.data]);

  const constituents = useConstituents({ ticker, top_n: 10 });

  return (
    <SectionAnchor id="sentimiento" title={t("title")} description={t("description")}>
      {sentiment.isLoading && <Skeleton variant="rect" height={320} />}
      {sentiment.isError && (
        <ErrorState
          title={t("error.title")}
          description={t("error.description")}
          onRetry={() => sentiment.refetch()}
        />
      )}

      {sentiment.data && (
        <div className="space-y-4">
          <LupaTooltip explanation={tLupa("vixScoreChart")}>
            <Card padding="md">
              <p className="text-xs uppercase tracking-widest text-[var(--text-muted)] mb-3">
                {t("vixScoreChart")}
              </p>
              <div style={{ width: "100%", height: 240 }}>
                <ResponsiveContainer>
                  <LineChart
                    data={series}
                    margin={{ top: 10, right: 20, left: 0, bottom: 0 }}
                  >
                    <XAxis
                      dataKey="date"
                      tick={{ fontSize: 10, fill: "var(--text-muted)" }}
                    />
                    <YAxis
                      domain={[-3, 3]}
                      tick={{ fontSize: 10, fill: "var(--text-muted)" }}
                    />
                    <Tooltip
                      contentStyle={{
                        background: "var(--bg-card)",
                        border: "1px solid var(--border)",
                        fontSize: 12,
                      }}
                    />
                    <ReferenceLine y={0} stroke="var(--border)" />
                    <Line
                      type="monotone"
                      dataKey="vix"
                      stroke="var(--accent)"
                      strokeWidth={2}
                      dot={false}
                    />
                  </LineChart>
                </ResponsiveContainer>
              </div>
            </Card>
          </LupaTooltip>

          <LupaTooltip explanation={tLupa("distribution")}>
            <Card padding="md">
              <p className="text-xs uppercase tracking-widest text-[var(--text-muted)] mb-3">
                {t("distribution")}
              </p>
              <div className="flex h-6 rounded-md overflow-hidden">
                <div
                  style={{
                    width: `${distribution.fear}%`,
                    background: "var(--danger)",
                  }}
                />
                <div
                  style={{
                    width: `${distribution.neutral}%`,
                    background: "var(--text-muted)",
                  }}
                />
                <div
                  style={{
                    width: `${distribution.greed}%`,
                    background: "var(--success)",
                  }}
                />
              </div>
              <div className="flex justify-between text-xs text-[var(--text-muted)] mt-2 font-mono">
                <span>
                  {t("fear")} {distribution.fear.toFixed(1)}%
                </span>
                <span>
                  {t("neutral")} {distribution.neutral.toFixed(1)}%
                </span>
                <span>
                  {t("greed")} {distribution.greed.toFixed(1)}%
                </span>
              </div>
            </Card>
          </LupaTooltip>

          {/* ── Company sentiment panel ── */}
          <div className="space-y-3">
            <div className="flex items-baseline justify-between gap-3">
              <div>
                <p className="text-xs uppercase tracking-widest text-[var(--text-muted)] font-display font-semibold">
                  {t("companies.title")}
                </p>
                <p className="text-[11px] text-[var(--text-muted)] mt-0.5">
                  {t("companies.subtitle")}
                </p>
              </div>
              {constituents.data && (
                <p className="text-[10px] text-[var(--text-muted)] font-mono shrink-0">
                  {t("companies.updatedAt")}: {constituents.data.updated_at
                    ? new Date(constituents.data.updated_at).toLocaleDateString()
                    : "—"}
                </p>
              )}
            </div>

            {constituents.isLoading && <Skeleton variant="rect" height={320} />}
            {constituents.isError && (
              <ErrorState
                title={t("error.title")}
                description={t("error.description")}
                onRetry={() => constituents.refetch()}
              />
            )}

            {constituents.data && (
              <>
                <Card padding="md">
                  <ul className="divide-y divide-[var(--border)]">
                    {constituents.data.constituents.map((c) => {
                      const dotColor =
                        c.sentiment_label === "positive" ? "var(--success)"
                        : c.sentiment_label === "negative" ? "var(--danger)"
                        : c.sentiment_label === "neutral"  ? "#f59e0b"
                        : "var(--text-muted)";

                      const scoreText =
                        c.sentiment_score !== null
                          ? `${c.sentiment_score >= 0 ? "+" : ""}${c.sentiment_score.toFixed(2)}`
                          : "—";

                      return (
                        <li
                          key={c.symbol}
                          className="py-2.5 flex items-center gap-3 first:pt-0 last:pb-0"
                        >
                          {/* Semáforo */}
                          <span
                            className="shrink-0 w-3 h-3 rounded-full"
                            style={{ background: dotColor }}
                            title={t(`companies.labels.${c.sentiment_label}`)}
                          />

                          {/* Rank + símbolo */}
                          <span className="shrink-0 w-5 text-right text-[10px] text-[var(--text-muted)] font-mono">
                            {c.rank}
                          </span>
                          <span className="shrink-0 w-14 font-mono text-xs font-semibold text-[var(--text-primary)]">
                            {c.symbol}
                          </span>

                          {/* Nombre */}
                          <span className="flex-1 text-xs text-[var(--text-muted)] truncate">
                            {c.name}
                          </span>

                          {/* Peso */}
                          <span className="shrink-0 text-[10px] font-mono text-[var(--text-muted)]">
                            {(c.weight * 100).toFixed(2)}%
                          </span>

                          {/* Score + artículos */}
                          <div className="shrink-0 text-right w-24">
                            <span
                              className="text-xs font-mono font-semibold"
                              style={{ color: dotColor }}
                            >
                              {scoreText}
                            </span>
                            <span className="block text-[10px] text-[var(--text-muted)]">
                              {c.n_articles > 0
                                ? `${c.n_articles} ${t("companies.articlesLabel")}`
                                : t("companies.noArticles")}
                            </span>
                          </div>
                        </li>
                      );
                    })}
                  </ul>
                </Card>


              </>
            )}
          </div>
        </div>
      )}
    </SectionAnchor>
  );
}
