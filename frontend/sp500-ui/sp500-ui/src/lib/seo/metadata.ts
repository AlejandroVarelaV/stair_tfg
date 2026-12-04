import type { Metadata } from "next";
import { locales, type Locale } from "@/i18n";

export const SITE_URL =
  process.env.NEXT_PUBLIC_SITE_URL ?? "https://www.stair-tfg.me";

export const SITE_NAME = "StAIr";

const OG_LOCALE: Record<Locale, string> = {
  es: "es_ES",
  en: "en_US",
  gl: "gl_ES",
};

/**
 * Builds the per-route Metadata slice shared by every page: self-referential
 * canonical, and Open Graph / Twitter fields that Next can't infer on its
 * own (url, locale). og:image / twitter:image come from the opengraph-image
 * file convention and don't need to be repeated here.
 *
 * The " — StAIr" suffix is baked in directly, as an `{ absolute }` title,
 * rather than left to the root layout's title.template: several routes
 * (e.g. /datos/[ticker]) need a sibling layout.tsx of their own for
 * metadata (their page.tsx is a Client Component and can't export
 * generateMetadata), and Next's ancestor-template propagation through
 * plain-string titles is inconsistent once two or more of these sibling
 * layouts are nested — some routes ended up with the suffix applied
 * twice, others not at all. `{ absolute }` always wins over any ancestor
 * template regardless of nesting depth, so every route behaves the same.
 */
export function buildPageMetadata({
  locale,
  path,
  title,
  description,
  titleAbsolute = false,
  availableLocales = locales,
}: {
  locale: Locale;
  /** Route path after the locale segment, e.g. "" | "/datos" | "/datos/SPY". */
  path: string;
  title: string;
  description: string;
  /** Use the bare title with no " — StAIr" suffix (used by the home page). */
  titleAbsolute?: boolean;
  /**
   * Locales in which this route actually exists; hreflang is emitted only
   * for these. Defaults to every locale. Routes whose content can be missing
   * in some locales (e.g. blog posts) must pass the real set.
   */
  availableLocales?: readonly Locale[];
}): Metadata {
  const url = `${SITE_URL}/${locale}${path}`;
  const languages: Record<string, string> = {};
  for (const loc of availableLocales) {
    languages[loc] = `${SITE_URL}/${loc}${path}`;
  }
  // x-default must point at a URL that exists: English when it's available,
  // otherwise the first available locale.
  const defaultLoc = availableLocales.includes("en")
    ? "en"
    : availableLocales[0];
  if (defaultLoc) languages["x-default"] = `${SITE_URL}/${defaultLoc}${path}`;
  const resolvedTitle = titleAbsolute ? title : `${title} — ${SITE_NAME}`;

  // The opengraph-image.tsx file convention only auto-populates
  // openGraph.images / twitter.images for the exact segment it lives in
  // ([locale]/). Any descendant segment whose own generateMetadata sets
  // `openGraph` (as this one does, for title/description/url/locale)
  // fully replaces the inherited openGraph object instead of merging into
  // it — including those auto-populated images. So every route that goes
  // through this helper has to declare the image explicitly.
  const image = {
    url: `${SITE_URL}/${locale}/opengraph-image`,
    width: 1200,
    height: 630,
    alt: SITE_NAME,
  };

  return {
    title: { absolute: resolvedTitle },
    description,
    alternates: { canonical: url, languages },
    openGraph: {
      title,
      description,
      url,
      locale: OG_LOCALE[locale],
      siteName: SITE_NAME,
      type: "website",
      images: [image],
    },
    twitter: {
      card: "summary_large_image",
      title,
      description,
      images: [image],
    },
  };
}
