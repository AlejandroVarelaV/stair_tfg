"use client";

import { useSearchParams, useRouter, usePathname, useParams } from "next/navigation";
import { notFound } from "next/navigation";
import { useCallback, useMemo } from "react";
import { useTranslations, useLocale } from "next-intl";
import Link from "next/link";

import { OverviewSection } from "@/components/datos/OverviewSection";
import { FeaturesSection } from "@/components/datos/FeaturesSection";
import { StatsSection } from "@/components/datos/StatsSection";
import { QualitySection } from "@/components/datos/QualitySection";
import { GranularityFilter } from "@/components/datos/GranularityFilter";
import { SentimentSection } from "@/components/datos/SentimentSection";
import { Button } from "@/components/common";
import { ArrowRight, ArrowLeft } from "lucide-react";
import { findMarket } from "@/lib/markets";
import type { GranularityKey } from "@/lib/utils/granularity-filter";
import { useFeatures } from "@/lib/api/hooks";
import { tradingDaysWindowISO } from "@/lib/utils/date-window";

const VALID_GRANULARITY: readonly GranularityKey[] = [
  "all", "mon", "tue", "wed", "thu", "fri",
  "weekly", "monthly", "yearly",
];

export default function DatosDetailPage() {
  const t = useTranslations("datos");
  const tMarkets = useTranslations("datos.markets");
  const locale = useLocale();
  const params = useParams<{ ticker: string }>();
  const search = useSearchParams();
  const router = useRouter();
  const pathname = usePathname();

  const ticker = (params.ticker ?? "").toUpperCase();
  const market = findMarket(ticker);

  if (!market) {
    notFound();
  }

  const filterRaw = search.get("filter") ?? "all";
  const filter: GranularityKey = (VALID_GRANULARITY as readonly string[]).includes(filterRaw)
    ? (filterRaw as GranularityKey)
    : "all";

  const setParam = useCallback(
    (key: string, value: string) => {
      const next = new URLSearchParams(search.toString());
      next.set(key, value);
      router.replace(`${pathname}?${next.toString()}`, { scroll: false });
    },
    [search, router, pathname]
  );

  // Fetch 90 days of features for date selector + sparklines (60d window)
  const featuresWindow = useMemo(() => tradingDaysWindowISO(90), []);
  const featuresQuery = useFeatures({
    ticker,
    start: featuresWindow.start,
    end: featuresWindow.end,
  });

  return (
    <main className="max-w-screen-2xl mx-auto px-6 lg:px-10 py-10 space-y-16">
      {/* Breadcrumb */}
      <nav className="flex items-center text-sm">
        <Link
          href={`/${locale}/datos`}
          className="inline-flex items-center gap-2 text-[var(--text-muted)] hover:text-[var(--accent)] transition-colors focus-visible:outline focus-visible:outline-2 focus-visible:outline-[var(--accent)] rounded-sm"
        >
          <ArrowLeft size={16} />
          <span>{t("backToMarkets")}</span>
        </Link>
      </nav>

      <header className="space-y-2">
        <p className="text-xs uppercase tracking-widest text-[var(--text-muted)] font-display font-semibold">
          {ticker}
        </p>
        <h1 className="font-display text-4xl font-bold text-[var(--text-primary)]">
          {tMarkets(market.nameKey)}
        </h1>
        <p className="text-[var(--text-muted)] max-w-2xl">{t("subtitle")}</p>
      </header>

      <OverviewSection ticker={ticker} />
      <FeaturesSection
        features={featuresQuery.data?.features ?? []}
        isLoading={featuresQuery.isLoading}
        isError={featuresQuery.isError}
        onRetry={() => featuresQuery.refetch()}
      />
      <StatsSection ticker={ticker} />
      <QualitySection ticker={ticker} />

      <GranularityFilter
        value={filter}
        onChange={(v) => setParam("filter", v)}
        ticker={ticker}
      />

      <SentimentSection ticker={ticker} />

      <footer className="flex justify-end pt-8 border-t border-[var(--border)]">
        <Link href={`/${locale}/predecir`}>
          <Button variant="primary" size="lg" rightIcon={<ArrowRight size={18} />}>
            {t("ctaPredict")}
          </Button>
        </Link>
      </footer>
    </main>
  );
}
