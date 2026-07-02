"use client";

import { useTranslations } from "next-intl";
import { MarketIndexCluster } from "@/components/datos/MarketIndexCluster";

export default function DatosIndexPage() {
  const t = useTranslations("datos");

  return (
    <main className="max-w-screen-2xl mx-auto px-6 lg:px-10 py-10 lg:py-14 space-y-10">
      <header className="space-y-2 text-center">
        <h1 className="font-display text-4xl font-bold text-[var(--text-primary)]">
          {t("indexTitle")}
        </h1>
        <p className="text-[var(--text-muted)] max-w-2xl mx-auto">
          {t("indexSubtitle")}
        </p>
      </header>

      <MarketIndexCluster />
    </main>
  );
}
