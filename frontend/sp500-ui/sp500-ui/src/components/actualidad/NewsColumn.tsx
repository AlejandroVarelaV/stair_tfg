"use client";

import { useNews, useBriefing } from "@/lib/api/hooks";
import { NewsCard } from "./NewsCard";
import { DailyBriefing } from "./DailyBriefing";
import { Skeleton, EmptyState } from "@/components/common";
import { useTranslations, useLocale } from "next-intl";
import Link from "next/link";

interface Props {
  ticker: string;
}

export function NewsColumn({ ticker }: Props) {
  const t = useTranslations("actualidad.news");
  const locale = useLocale();
  const news = useNews(ticker, 8);
  const briefing = useBriefing(ticker);

  return (
    <div className="space-y-6">
      <Link
        href={`/${locale}/datos/SPY#sentimiento`}
        className="block focus-visible:outline focus-visible:outline-2 focus-visible:outline-[var(--accent)] rounded-md"
      >
        <h2 className="font-display text-lg uppercase tracking-widest text-[var(--text-primary)] mb-3 hover:text-[var(--accent)] transition-colors">
          {t("title")}
        </h2>
      </Link>

      <DailyBriefing
        data={briefing.data}
        isLoading={briefing.isLoading}
        isError={briefing.isError}
      />

      {news.isLoading && (
        <div className="space-y-3">
          {Array.from({ length: 4 }).map((_, i) => (
            <Skeleton key={i} variant="rect" height={88} />
          ))}
        </div>
      )}

      {news.isError && (
        <EmptyState
          title={t("pendingTitle")}
          description={t("pendingDescription")}
        />
      )}

      {news.data && news.data.length === 0 && (
        <EmptyState
          title={t("emptyTitle")}
          description={t("emptyDescription")}
        />
      )}

      {news.data && news.data.length > 0 && (
        <ul className="space-y-3">
          {news.data.map((item) => (
            <li key={item.id}>
              <NewsCard item={item} />
            </li>
          ))}
        </ul>
      )}
    </div>
  );
}

NewsColumn.displayName = "NewsColumn";
