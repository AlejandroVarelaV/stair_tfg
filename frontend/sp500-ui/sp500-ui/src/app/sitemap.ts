import type { MetadataRoute } from "next";
import { locales } from "@/i18n";
import { getAllPostParams } from "@/lib/blog/posts";

const SITE_URL =
  process.env.NEXT_PUBLIC_SITE_URL ?? "https://www.stair-tfg.me";

const PUBLIC_PATHS = [
  "",
  "/datos",
  "/modelos",
  "/predecir",
  "/simulacion",
  "/datos/SPY",
  "/aviso-legal",
  "/privacidad",
  "/terminos",
  "/blog",
  "/about",
];

export default function sitemap(): MetadataRoute.Sitemap {
  const staticEntries = locales.flatMap((locale) =>
    PUBLIC_PATHS.map((path) => ({
      url: `${SITE_URL}/${locale}${path}`,
    }))
  );

  const postEntries = getAllPostParams().map(({ locale, slug }) => ({
    url: `${SITE_URL}/${locale}/blog/${slug}`,
  }));

  return [...staticEntries, ...postEntries];
}
