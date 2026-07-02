"use client";

import { useTranslations } from "next-intl";
import { BacktestPanel } from "@/components/simulacion/BacktestPanel";

export default function SimulacionPage() {
  const t = useTranslations("simulacion");

  return (
    <main className="max-w-screen-2xl mx-auto px-6 lg:px-10 py-10 space-y-10">
      <header className="space-y-2 text-center">
        <h1 className="font-display text-4xl font-bold text-[var(--text-primary)]">
          {t("title")}
        </h1>
        <p className="text-[var(--text-muted)] max-w-2xl mx-auto">
          {t("subtitle")}
        </p>
      </header>

      <BacktestPanel />
    </main>
  );
}
