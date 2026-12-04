"use client";

import { useTranslations } from "next-intl";
import { SectionHeader } from "./SectionHeader";
import { Card } from "./Card";

interface LegalSection {
  heading: string;
  body: string;
}

type LegalNamespace = "avisoLegal" | "privacidad" | "terminos";

export function LegalPage({ namespace }: { namespace: LegalNamespace }) {
  const t = useTranslations(`legal.${namespace}`);
  const sections = t.raw("sections") as LegalSection[];

  return (
    <main className="relative w-full min-h-screen">
      <SectionHeader />
      <div className="max-w-3xl mx-auto px-6 py-16">
        <Card padding="lg" className="space-y-6">
          <div className="space-y-1">
            <h1 className="font-display text-2xl font-bold text-[var(--text-primary)]">
              {t("title")}
            </h1>
            <p className="text-xs text-[var(--text-muted)]">{t("lastUpdated")}</p>
          </div>

          <div className="space-y-5">
            {sections.map((section, i) => (
              <section key={i} className="space-y-1.5">
                <h2 className="font-display text-sm font-semibold text-[var(--text-primary)]">
                  {section.heading}
                </h2>
                <p className="text-sm leading-relaxed text-[var(--text-muted)]">
                  {section.body}
                </p>
              </section>
            ))}
          </div>
        </Card>
      </div>
    </main>
  );
}

LegalPage.displayName = "LegalPage";
