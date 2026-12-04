import type { Metadata } from "next";
import { getTranslations } from "next-intl/server";
import { LegalPage } from "@/components/common/LegalPage";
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
  const t = await getTranslations({ locale, namespace: "meta.avisoLegal" });

  return buildPageMetadata({
    locale,
    path: "/aviso-legal",
    title: t("title"),
    description: t("description"),
  });
}

export default function AvisoLegalPage() {
  return <LegalPage namespace="avisoLegal" />;
}
