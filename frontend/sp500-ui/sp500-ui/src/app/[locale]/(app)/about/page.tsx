import type { Metadata } from "next";
import Link from "next/link";
import { getTranslations } from "next-intl/server";
import { Card } from "@/components/common/Card";
import { buildPageMetadata } from "@/lib/seo/metadata";
import { locales, defaultLocale, type Locale } from "@/i18n";

export async function generateMetadata({
  params,
}: {
  params: { locale: string };
}): Promise<Metadata> {
  const locale = locales.includes(params.locale as Locale)
    ? (params.locale as Locale)
    : defaultLocale;
  const t = await getTranslations({ locale, namespace: "meta.about" });

  return buildPageMetadata({
    locale,
    path: "/about",
    title: t("title"),
    description: t("description"),
  });
}

export default async function AboutPage({
  params,
}: {
  params: { locale: string };
}) {
  const locale = locales.includes(params.locale as Locale)
    ? (params.locale as Locale)
    : defaultLocale;
  const t = await getTranslations({ locale, namespace: "about" });

  const items = ["item1", "item2", "item3"] as const;
  const stackItems = ["item1", "item2", "item3", "item4", "item5"] as const;

  return (
    <main className="max-w-3xl mx-auto px-6 py-16 space-y-12">
      <header className="space-y-3">
        <h1 className="font-display text-2xl md:text-3xl font-bold text-[var(--text-primary)]">
          {t("h1")}
        </h1>
        <p className="text-sm md:text-base text-[var(--text-muted)] leading-relaxed">
          {t("tagline")}
        </p>
      </header>

      <Card padding="lg" className="space-y-3">
        <h2 className="font-display text-lg font-semibold text-[var(--text-primary)]">
          {t("notADemo.title")}
        </h2>
        <p className="text-sm md:text-base leading-relaxed text-[var(--text-muted)]">
          {t("notADemo.body")}
        </p>
      </Card>

      <section className="space-y-4">
        <h2 className="font-display text-lg font-semibold text-[var(--text-primary)]">
          {t("threeThings.title")}
        </h2>
        <div className="space-y-4">
          {items.map((item) => (
            <Card key={item} padding="lg" className="space-y-2">
              <h3 className="font-display text-base font-semibold text-[var(--text-primary)]">
                {t(`threeThings.${item}.title`)}
              </h3>
              <p className="text-sm md:text-base leading-relaxed text-[var(--text-muted)]">
                {t.rich(`threeThings.${item}.body`, {
                  home: (chunks) => (
                    <Link
                      href={`/${locale}#honest-result`}
                      className="text-[var(--accent)] underline underline-offset-2"
                    >
                      {chunks}
                    </Link>
                  ),
                })}
              </p>
            </Card>
          ))}
        </div>
      </section>

      <section className="grid grid-cols-1 sm:grid-cols-2 gap-8">
        <div className="space-y-2">
          <h2 className="text-xs font-display font-semibold tracking-widest uppercase text-[var(--text-primary)]">
            {t("connect.stackTitle")}
          </h2>
          <ul className="space-y-1">
            {stackItems.map((item) => (
              <li
                key={item}
                className="text-sm text-[var(--text-muted)]"
              >
                {t(`connect.stack.${item}`)}
              </li>
            ))}
          </ul>
        </div>

        <div className="space-y-2">
          <h2 className="text-xs font-display font-semibold tracking-widest uppercase text-[var(--text-primary)]">
            {t("connect.linksTitle")}
          </h2>
          <ul className="space-y-1">
            <li>
              <a
                href="https://github.com/AlejandroVarelaV/stair_tfg"
                target="_blank"
                rel="noopener noreferrer"
                className="text-sm text-[var(--accent)] underline underline-offset-2"
              >
                {t("connect.github")}
              </a>
            </li>
            <li>
              <a
                href="https://www.linkedin.com/in/alejandro-varela-v%C3%A1zquez-2383042b5/"
                target="_blank"
                rel="noopener noreferrer"
                className="text-sm text-[var(--accent)] underline underline-offset-2"
              >
                {t("connect.linkedin")}
              </a>
            </li>
            <li>
              <a
                href="mailto:avarela@stair-tfg.me"
                className="text-sm text-[var(--accent)] underline underline-offset-2"
              >
                {t("connect.email")}
              </a>
            </li>
          </ul>
        </div>
      </section>
    </main>
  );
}
