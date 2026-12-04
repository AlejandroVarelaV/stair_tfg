import { getRequestConfig } from "next-intl/server";
import { notFound } from "next/navigation";

export const locales = ["es", "gl", "en"] as const;
export type Locale = (typeof locales)[number];
// Fallback de la negociación de idioma del middleware de next-intl, que
// prueba en orden: prefijo de la URL → cookie NEXT_LOCALE (visita previa) →
// Accept-Language del navegador → este valor. Solo decide para visitantes
// cuyo navegador no pide ninguno de los tres idiomas soportados.
export const defaultLocale: Locale = "en";

export default getRequestConfig(async ({ requestLocale }) => {
  const requested = await requestLocale;
  const locale = locales.includes(requested as Locale)
    ? (requested as Locale)
    : defaultLocale;

  if (!locales.includes(requested as Locale) && requested !== undefined) {
    notFound();
  }

  return {
    locale,
    messages: (await import(`./messages/${locale}.json`)).default,
  };
});
