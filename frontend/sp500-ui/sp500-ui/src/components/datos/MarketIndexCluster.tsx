"use client";

import { useTranslations, useLocale } from "next-intl";
import Link from "next/link";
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
      {MARKETS.map((m) => (
        <Link
          key={m.ticker}
          href={`/${locale}/datos/${m.ticker}`}
          className="rounded-full focus-visible:outline focus-visible:outline-2 focus-visible:outline-[var(--accent)]"
          aria-label={t("openDetail", { name: t(m.nameKey) })}
        >
          <IndexBubble
            ticker={m.ticker}
            displayName={t(m.nameKey)}
            size={isSingle ? "xl" : "lg"}
          />
        </Link>
      ))}
    </section>
  );
}

MarketIndexCluster.displayName = "MarketIndexCluster";
