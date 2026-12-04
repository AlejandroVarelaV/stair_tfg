"use client";

import { useMemo } from "react";
import { useTranslations, useLocale } from "next-intl";
import { useSearchParams, useRouter, usePathname } from "next/navigation";
import Link from "next/link";
import { ErrorState, RevealOnView, Skeleton } from "@/components/common";
import { ModelDeckCard } from "./ModelDeckCard";
import { useModelsList, useModelsPerformance } from "@/lib/api/hooks";
import { aggregateAcrossHorizons } from "@/lib/utils/models-aggregate";

const FAMILY_ORDER = [
  "baseline_mean",
  "ridge",
  "lasso",
  "random_forest",
  "xgboost",
  "lstm",
  "gru",
  "random_forest_clf",
  "xgboost_clf",
  "stacking_clf",
] as const;

type Granularity = "daily" | "weekly" | "monthly";

const GRANULARITIES: { key: Granularity; labelKey: string }[] = [
  { key: "daily",   labelKey: "daily"   },
  { key: "weekly",  labelKey: "weekly"  },
  { key: "monthly", labelKey: "monthly" },
];

function isGranularity(s: string | null): s is Granularity {
  return s === "daily" || s === "weekly" || s === "monthly";
}

export function ModelDeck() {
  const t  = useTranslations("modelos");
  const tG = useTranslations("modelos.granularity");
  const locale = useLocale();

  const search   = useSearchParams();
  const router   = useRouter();
  const pathname = usePathname();

  const granularityRaw = search.get("granularity");
  const granularity: Granularity = isGranularity(granularityRaw) ? granularityRaw : "daily";

  function setGranularity(g: Granularity) {
    const next = new URLSearchParams(search.toString());
    next.set("granularity", g);
    router.replace(`${pathname}?${next.toString()}`, { scroll: false });
  }

  const list = useModelsList();
  const h1   = useModelsPerformance({ horizon: 1,  granularity });
  const h5   = useModelsPerformance({ horizon: 5,  granularity });
  const h21  = useModelsPerformance({ horizon: 21, granularity });

  const isLoading = list.isLoading || h1.isLoading || h5.isLoading || h21.isLoading;
  const isError   = list.isError   || h1.isError   || h5.isError   || h21.isError;

  const aggregated = useMemo(
    () =>
      aggregateAcrossHorizons(
        h1.data?.models  ?? [],
        h5.data?.models  ?? [],
        h21.data?.models ?? []
      ),
    [h1.data, h5.data, h21.data]
  );

  // B&H reference: Sharpe OOS del baseline_mean por horizonte
  const bAndHSharpes = useMemo(() => {
    const bh = aggregated.find((m) => m.model_name === "baseline_mean");
    return {
      h1:  bh?.byHorizon.h1?.oos_metrics.sharpe_ratio_oos  ?? null,
      h5:  bh?.byHorizon.h5?.oos_metrics.sharpe_ratio_oos  ?? null,
      h21: bh?.byHorizon.h21?.oos_metrics.sharpe_ratio_oos ?? null,
    };
  }, [aggregated]);

  // Corona: mejor modelo ML global por Sharpe OOS (excl. baseline_mean)
  // Scan explícito — no depende del orden reg-before-clf dentro de aggregated
  const globalBestName = aggregated.reduce<{ name: string; sharpe: number } | null>(
    (best, m) => {
      if (m.model_name === "baseline_mean") return best;
      const s = m.bestSharpe ?? -Infinity;
      return !best || s > best.sharpe ? { name: m.model_name, sharpe: s } : best;
    },
    null
  )?.name ?? null;

  const decks = useMemo(
    () =>
      FAMILY_ORDER.filter((name) => name !== "baseline_mean").map((name) => {
        const meta = list.data?.models.find((m) => m.name === name);
        const perf = aggregated.find((m) => m.model_name === name);
        if (!meta && !perf) return null;
        return { name, meta: meta ?? null, perf: perf ?? null, isGlobalBest: globalBestName === name };
      }).filter((x): x is NonNullable<typeof x> => x !== null),
    [list.data, aggregated, globalBestName]
  );

  if (isError) {
    return (
      <ErrorState
        title={t("error.title")}
        description={t("error.description")}
        onRetry={() => {
          list.refetch();
          h1.refetch();
          h5.refetch();
          h21.refetch();
        }}
      />
    );
  }

  return (
    <section className="space-y-6">
      {/* Selector de granularidad */}
      <div className="flex flex-col items-center gap-1 sm:flex-row sm:gap-3 sm:justify-center">
        <span className="text-[11px] uppercase tracking-widest text-[var(--text-muted)] font-display font-semibold">
          {t("granularityLabel")}
        </span>
        <div
          role="group"
          aria-label={t("granularityLabel")}
          className="inline-flex rounded-md overflow-hidden border border-[var(--border)]"
        >
          {GRANULARITIES.map((g) => {
            const active = granularity === g.key;
            return (
              <button
                key={g.key}
                onClick={() => setGranularity(g.key)}
                aria-pressed={active}
                className={`px-4 py-1.5 text-xs font-display font-semibold transition-colors ${
                  active
                    ? "bg-[var(--accent)] text-[#080c10]"
                    : "text-[var(--text-primary)] opacity-70 hover:opacity-100 hover:bg-[var(--bg-card-hover)]"
                }`}
              >
                {tG(g.labelKey)}
              </button>
            );
          })}
        </div>
      </div>

      {isLoading ? (
        <div className="grid gap-6 grid-cols-1 sm:grid-cols-2 lg:grid-cols-3 xl:grid-cols-4 justify-items-center">
          {Array.from({ length: 9 }).map((_, i) => (
            <Skeleton key={i} variant="rect" width={240} height={320} />
          ))}
        </div>
      ) : (
        <div
          role="list"
          className="grid gap-6 grid-cols-1 sm:grid-cols-2 lg:grid-cols-3 xl:grid-cols-4 justify-items-center items-start"
        >
          {decks.map((d, i) => (
            // role="listitem" va en el envoltorio: sobre el <a> anulaba su rol de enlace.
            <RevealOnView key={d.name} index={i} role="listitem">
              <Link
                href={`/${locale}/modelos/${d.name}?granularity=${granularity}`}
                className={
                  "group block rounded-[14px] cursor-pointer transition-shadow duration-200 " +
                  "hover:ring-2 hover:ring-[var(--accent)] " +
                  "focus-visible:outline-none focus-visible:ring-4 focus-visible:ring-[var(--accent)]"
                }
                aria-label={t("openDetail", { name: t(`families.${d.name}`) })}
              >
                <ModelDeckCard
                  name={d.name}
                  meta={d.meta}
                  perf={d.perf}
                  isGlobalBest={d.isGlobalBest}
                  bAndHSharpes={bAndHSharpes}
                />
              </Link>
            </RevealOnView>
          ))}
        </div>
      )}
    </section>
  );
}

ModelDeck.displayName = "ModelDeck";
