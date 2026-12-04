import Link from "next/link";
import { getTranslations } from "next-intl/server";
import { clsx } from "clsx";
import { ArrowRight } from "lucide-react";
import { RevealOnView } from "@/components/common";
import type { Locale } from "@/i18n";

// Orden narrativo de home.about: de los datos al dinero. Simulación cierra la
// historia y ocupa la fila completa.
const STEPS = ["datos", "modelos", "predecir", "simulacion"] as const;
const FINALE = "simulacion";

export async function SectionsTour({ locale }: { locale: Locale }) {
  const t = await getTranslations({ locale, namespace: "home.tour" });

  return (
    <section
      id="tour"
      className="w-full border-t border-[var(--border)]"
      aria-labelledby="tour-heading"
    >
      <div className="max-w-5xl mx-auto px-6 py-16 md:py-24 space-y-10">
        <div className="space-y-3 max-w-3xl">
          <h2
            id="tour-heading"
            className="font-display text-xl md:text-2xl font-bold text-[var(--text-primary)]"
          >
            {t("heading")}
          </h2>
          <p className="text-sm md:text-base leading-relaxed text-[var(--text-muted)]">
            {t("intro")}
          </p>
        </div>

        <div role="list" className="grid gap-4 grid-cols-1 md:grid-cols-3">
          {STEPS.map((key, i) => {
            const isFinale = key === FINALE;
            return (
              <RevealOnView
                key={key}
                index={i}
                role="listitem"
                className={clsx("h-full", isFinale && "md:col-span-3")}
              >
                <Link
                  href={`/${locale}/${key}`}
                  className={clsx(
                    "group flex h-full flex-col rounded-md border transition-shadow duration-200",
                    "hover:ring-2 hover:ring-[var(--accent)]",
                    "focus-visible:outline-none focus-visible:ring-4 focus-visible:ring-[var(--accent)]",
                    isFinale
                      ? "gap-4 p-6 md:p-10 border-2 border-[var(--accent)] bg-[var(--accent-soft)]"
                      : "gap-3 p-5 border-[var(--border)] bg-[var(--bg-card)] hover:bg-[var(--bg-card-hover)]"
                  )}
                >
                  <span className="text-xs font-display font-semibold uppercase tracking-widest text-[var(--accent)]">
                    {isFinale ? t("finaleEyebrow") : `${i + 1} / ${STEPS.length}`}
                  </span>
                  <span
                    className={clsx(
                      "font-display font-bold text-[var(--text-primary)]",
                      isFinale ? "text-2xl md:text-3xl" : "text-lg"
                    )}
                  >
                    {t(`${key}.title`)}
                  </span>
                  <span
                    className={clsx(
                      "leading-relaxed text-[var(--text-muted)]",
                      isFinale ? "text-sm md:text-lg max-w-3xl" : "text-sm flex-1"
                    )}
                  >
                    {t(`${key}.description`)}
                  </span>
                  {isFinale ? (
                    // Aspecto de botón primario sin anidar un <button> dentro del enlace.
                    <span className="inline-flex w-fit items-center gap-2 rounded-md px-6 py-3 text-base font-ui font-semibold bg-[var(--accent)] text-[#080c10] transition-colors duration-150 group-hover:bg-[var(--accent-strong)]">
                      {t("finaleCta")}
                      <ArrowRight size={18} aria-hidden="true" className="transition-transform duration-150 group-hover:translate-x-1" />
                    </span>
                  ) : (
                    <ArrowRight
                      size={18}
                      aria-hidden="true"
                      className="text-[var(--accent)] transition-transform duration-150 group-hover:translate-x-1"
                    />
                  )}
                </Link>
              </RevealOnView>
            );
          })}
        </div>
      </div>
    </section>
  );
}

SectionsTour.displayName = "SectionsTour";
