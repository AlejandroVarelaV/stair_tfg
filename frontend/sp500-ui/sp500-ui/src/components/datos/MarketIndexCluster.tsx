"use client";

import { useTranslations, useLocale } from "next-intl";
import Link from "next/link";
import { RevealOnView } from "@/components/common";
import { MARKETS } from "@/lib/markets";
import { IndexBubble } from "./IndexBubble";

export function MarketIndexCluster() {
  const t = useTranslations("datos.markets");
  const locale = useLocale();

  const isSingle = MARKETS.length === 1;

  return (
    <section
      className={
        isSingle
          ? "flex justify-center"
          : "grid gap-10 grid-cols-1 sm:grid-cols-2 lg:grid-cols-3 xl:grid-cols-4 justify-items-center"
      }
    >
      {MARKETS.map((m, i) => (
        <RevealOnView key={m.ticker} index={i}>
          <Link
            href={`/${locale}/datos/${m.ticker}`}
            className={
              "block rounded-full cursor-pointer transition-shadow duration-200 " +
              "hover:ring-2 hover:ring-[var(--accent)] " +
              "focus-visible:outline-none focus-visible:ring-4 focus-visible:ring-[var(--accent)]"
            }
            aria-label={t("openDetail", { name: t(m.nameKey) })}
          >
            <IndexBubble
              ticker={m.ticker}
              displayName={t(m.nameKey)}
              size={isSingle ? "xl" : "lg"}
              ctaLabel={t("viewDetailCta")}
            />
          </Link>
        </RevealOnView>
      ))}
    </section>
  );
}

MarketIndexCluster.displayName = "MarketIndexCluster";
