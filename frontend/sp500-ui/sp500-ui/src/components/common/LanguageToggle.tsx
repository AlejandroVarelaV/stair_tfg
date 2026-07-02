"use client";

import { useLocale, useTranslations } from "next-intl";
import { useRouter, usePathname } from "next/navigation";
import { clsx } from "clsx";
import type { Locale } from "@/i18n";

const LOCALES: { code: Locale; letter: string }[] = [
  { code: "es", letter: "C" },
  { code: "en", letter: "E" },
  { code: "gl", letter: "G" },
];

export function LanguageToggle() {
  const locale = useLocale() as Locale;
  const pathname = usePathname();
  const router = useRouter();
  const t = useTranslations("common");

  function switchTo(target: Locale) {
    if (target === locale) return;
    const segments = pathname.split("/");
    segments[1] = target;
    router.push(segments.join("/"));
  }

  return (
    <div
      role="group"
      aria-label={t("languageToggle")}
      className="inline-flex items-center rounded-md overflow-hidden"
      style={{ border: "1px solid var(--header-border)" }}
    >
      {LOCALES.map((loc) => {
        const active = locale === loc.code;
        return (
          <button
            key={loc.code}
            onClick={() => switchTo(loc.code)}
            aria-current={active ? "true" : "false"}
            aria-label={t(`languages.${loc.code}` as Parameters<typeof t>[0])}
            title={t(`languages.${loc.code}` as Parameters<typeof t>[0])}
            className={clsx(
              "w-7 h-7 text-xs font-display font-bold uppercase tracking-wider transition-colors",
              "focus-visible:outline focus-visible:outline-2 focus-visible:outline-[var(--accent)]"
            )}
            style={{
              background: active ? "var(--accent)" : "transparent",
              color: active ? "#080c10" : "var(--header-fg)",
              opacity: active ? 1 : 0.55,
            }}
          >
            {loc.letter}
          </button>
        );
      })}
    </div>
  );
}

LanguageToggle.displayName = "LanguageToggle";
