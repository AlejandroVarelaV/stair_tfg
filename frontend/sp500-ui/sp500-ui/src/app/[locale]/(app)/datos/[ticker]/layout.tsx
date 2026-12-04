import type { Metadata } from "next";
import { getTranslations } from "next-intl/server";
import { buildPageMetadata } from "@/lib/seo/metadata";
import { locales, defaultLocale, type Locale } from "@/i18n";

export async function generateMetadata({
  params,
}: {
  params: { locale: string; ticker: string };
}): Promise<Metadata> {
  const locale = locales.includes(params.locale as Locale)
    ? (params.locale as Locale)
    : defaultLocale;
  const ticker = (params.ticker ?? "").toUpperCase();

  if (ticker === "SPY") {
    const t = await getTranslations({ locale, namespace: "meta.datosSpy" });
    return buildPageMetadata({
      locale,
      path: "/datos/SPY",
      title: t("title"),
      description: t("description"),
    });
  }

  const t = await getTranslations({ locale, namespace: "meta.datos" });
  return buildPageMetadata({
    locale,
    path: `/datos/${ticker}`,
    title: `${ticker} — ${t("title")}`,
    description: t("description"),
  });
}

export default function DatosTickerLayout({
  children,
}: {
  children: React.ReactNode;
}) {
  return children;
}
