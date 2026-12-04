import fs from "fs";
import path from "path";
import type { Metadata } from "next";
import { getTranslations } from "next-intl/server";
import { Hero } from "@/components/landing/Hero";
import { About } from "@/components/landing/About";
import { Carousel } from "@/components/landing/Carousel";
import { SectionsTour } from "@/components/landing/SectionsTour";
import { SectionHeader } from "@/components/common/SectionHeader";
import { MarketSectionClient } from "@/components/landing/MarketSectionClient";
import { buildPageMetadata, SITE_URL, SITE_NAME } from "@/lib/seo/metadata";
import { locales, defaultLocale, type Locale } from "@/i18n";

const IMAGE_EXTS = new Set([".svg", ".png", ".jpg", ".jpeg", ".webp", ".gif"]);

export async function generateMetadata({
  params,
}: {
  params: { locale: string };
}): Promise<Metadata> {
  const locale = locales.includes(params.locale as Locale)
    ? (params.locale as Locale)
    : defaultLocale;
  const t = await getTranslations({ locale, namespace: "meta.home" });

  return buildPageMetadata({
    locale,
    path: "",
    title: t("title"),
    description: t("description"),
    titleAbsolute: true,
  });
}

function getCarouselImages(): string[] {
  const dir = path.join(process.cwd(), "public", "landing");
  try {
    return fs
      .readdirSync(dir)
      .filter((f) => {
        if (f.startsWith(".")) return false;
        return IMAGE_EXTS.has(path.extname(f).toLowerCase());
      })
      .sort()
      .map((f) => `/landing/${encodeURIComponent(f)}`);
  } catch {
    return [];
  }
}

export default async function LandingPage({
  params,
}: {
  params: { locale: string };
}) {
  const locale = locales.includes(params.locale as Locale)
    ? (params.locale as Locale)
    : defaultLocale;
  const t = await getTranslations({ locale, namespace: "meta.home" });
  const carouselImages = getCarouselImages();

  const jsonLd = {
    "@context": "https://schema.org",
    "@type": "WebApplication",
    name: SITE_NAME,
    url: `${SITE_URL}/${locale}`,
    description: t("description"),
    applicationCategory: "FinanceApplication",
    operatingSystem: "Web",
  };

  return (
    <main className="relative w-full">
      <script
        type="application/ld+json"
        dangerouslySetInnerHTML={{ __html: JSON.stringify(jsonLd) }}
      />
      <SectionHeader />

      {/* Mobile: single column, hero centred. lg+: 60/40 split with carousel */}
      <div className="grid h-screen lg:grid-cols-[60%_40%]">
        <div className="relative z-10 flex items-center">
          <Hero />
        </div>

        <div className="relative hidden lg:block">
          <Carousel images={carouselImages} />
        </div>
      </div>
      <About locale={locale} />
      <section
        id="market-section"
        className="min-h-screen w-full flex flex-col"
      >
        <div className="flex-1 px-4 md:px-8 lg:px-12 py-8">
          <MarketSectionClient />
        </div>
      </section>
      <SectionsTour locale={locale} />
    </main>
  );
}
