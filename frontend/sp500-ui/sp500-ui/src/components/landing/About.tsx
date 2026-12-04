import type { ReactNode } from "react";
import Link from "next/link";
import { getTranslations } from "next-intl/server";
import type { Locale } from "@/i18n";

const inlineLinkClass = "text-[var(--accent)] underline underline-offset-2";

export async function About({ locale }: { locale: Locale }) {
  const t = await getTranslations({ locale, namespace: "home.about" });

  // Enlaces en línea hacia las secciones que el propio texto menciona.
  const sectionLink = (section: string) => (chunks: ReactNode) => (
    <Link href={`/${locale}/${section}`} className={inlineLinkClass}>
      {chunks}
    </Link>
  );

  return (
    <section id="about" className="w-full border-t border-[var(--border)]">
      <div className="max-w-3xl mx-auto px-6 py-16 md:py-24 space-y-14">
        <div className="space-y-4">
          <h2 className="font-display text-xl md:text-2xl font-bold text-[var(--text-primary)]">
            {t("block1.heading")}
          </h2>
          <p className="text-sm md:text-base leading-relaxed text-[var(--text-muted)]">
            {t.rich("block1.paragraph1", {
              datos: sectionLink("datos"),
              modelos: sectionLink("modelos"),
            })}
          </p>
          <p className="text-sm md:text-base leading-relaxed text-[var(--text-muted)]">
            {t.rich("block1.paragraph2", {
              predecir: sectionLink("predecir"),
              simulacion: sectionLink("simulacion"),
            })}
          </p>
        </div>

        {/* Destino del enlace de /about (about.threeThings.item3). */}
        <div id="honest-result" className="space-y-4 scroll-mt-28">
          <h2 className="font-display text-xl md:text-2xl font-bold text-[var(--text-primary)]">
            {t("block2.heading")}
          </h2>
          <p className="text-sm md:text-base leading-relaxed text-[var(--text-muted)]">
            {t("block2.paragraph1")}
          </p>
          <p className="text-sm md:text-base leading-relaxed text-[var(--text-muted)]">
            {t("block2.paragraph2")}
          </p>
        </div>

        <div className="space-y-4">
          <h2 className="font-display text-xl md:text-2xl font-bold text-[var(--text-primary)]">
            {t("block3.heading")}
          </h2>
          <p className="text-sm md:text-base leading-relaxed text-[var(--text-muted)]">
            {t("block3.paragraph1")}
          </p>
          <p className="text-sm md:text-base leading-relaxed text-[var(--text-muted)]">
            {t.rich("block3.contact", {
              email: (chunks) => (
                <a href="mailto:avarela@stair-tfg.me" className={inlineLinkClass}>
                  {chunks}
                </a>
              ),
            })}
          </p>
        </div>

        <div className="space-y-4">
          <h2 className="font-display text-xl md:text-2xl font-bold text-[var(--text-primary)]">
            {t("block4.heading")}
          </h2>
          <p className="text-sm md:text-base leading-relaxed text-[var(--text-muted)]">
            {t("block4.paragraph")}
          </p>
          <a
            href={`/${locale}/blog`}
            className="inline-block text-sm md:text-base font-semibold text-[var(--accent)] underline underline-offset-2"
          >
            {t("block4.linkText")}
          </a>
        </div>

        <div className="space-y-4">
          <h2 className="font-display text-xl md:text-2xl font-bold text-[var(--text-primary)]">
            {t("block5.heading")}
          </h2>
          <p className="text-sm md:text-base leading-relaxed text-[var(--text-muted)]">
            {t("block5.paragraph")}
          </p>
          <a
            href={`/${locale}/about`}
            className="inline-block text-sm md:text-base font-semibold text-[var(--accent)] underline underline-offset-2"
          >
            {t("block5.linkText")}
          </a>
        </div>
      </div>
    </section>
  );
}

About.displayName = "About";
