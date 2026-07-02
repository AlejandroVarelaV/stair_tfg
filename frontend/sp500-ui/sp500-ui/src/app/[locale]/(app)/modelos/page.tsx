"use client";

import { useTranslations } from "next-intl";
import { ModelDeck } from "@/components/modelos/ModelDeck";

export default function ModelosIndexPage() {
  const t = useTranslations("modelos");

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

      {/* Disclaimer banner */}
      <div
        className="rounded-lg border px-4 py-3 text-xs leading-relaxed text-center"
        style={{
          borderColor: "var(--border)",
          background:  "var(--bg-card)",
          color:       "var(--text-muted)",
        }}
      >
        <span
          dangerouslySetInnerHTML={{ __html: t.raw("metricsDisclaimer") as string }}
        />
        <span className="block mt-1 opacity-75">{t("oosNote")}</span>
      </div>

      <ModelDeck />
    </main>
  );
}
