"use client";

import { useState } from "react";
import Link from "next/link";
import { usePathname } from "next/navigation";
import { useLocale, useTranslations } from "next-intl";
import { clsx } from "clsx";
import { Menu, X } from "lucide-react";
import { ThemeToggle } from "./ThemeToggle";
import { LanguageToggle } from "./LanguageToggle";
import { LupaToggle } from "./LupaToggle";

const navKeys = [
  "datos",
  "modelos",
  "predecir",
  "simulacion",
] as const;

export function SectionHeader() {
  const t = useTranslations("nav");
  const locale = useLocale();
  const pathname = usePathname();
  const [isOpen, setIsOpen] = useState(false);

  return (
    <header
      className="sticky top-0 z-40 w-full transition-colors duration-400"
      style={{
        background: "var(--header-bg)",
        color: "var(--header-fg)",
        borderBottom: "1px solid var(--header-border)",
      }}
    >
      {/* ── Barra principal ─────────────────────────────────────────────── */}
      <div className="max-w-screen-2xl mx-auto px-4 lg:px-8 h-24 flex items-center gap-3 lg:gap-12">

        {/* Logo — Syne 800; 2rem mobile / 2.75rem desktop */}
        <Link
          href={`/${locale}`}
          className={clsx(
            "font-display font-extrabold shrink-0 rounded-sm leading-none",
            "text-[2rem] lg:text-[2.75rem]",
            "text-[var(--header-fg)]",
            "focus-visible:outline focus-visible:outline-2 focus-visible:outline-[var(--accent)]"
          )}
          style={{ letterSpacing: "0.02em" }}
        >
          St<span className="text-[var(--accent)]">AI</span>r
        </Link>

        {/* Nav horizontal — solo escritorio (lg+) */}
        <nav
          className="hidden lg:flex items-center gap-12 flex-1 justify-center"
          aria-label="Navegación principal"
        >
          {navKeys.map((key) => {
            const href = `/${locale}/${key}`;
            const isActive =
              pathname === href || pathname.startsWith(href + "/");
            return (
              <Link
                key={key}
                href={href}
                className={clsx(
                  "relative px-2 py-2 font-display font-semibold rounded-sm transition-colors duration-150",
                  "focus-visible:outline focus-visible:outline-2 focus-visible:outline-[var(--accent)]",
                  isActive
                    ? "text-[var(--accent)]"
                    : "text-[var(--header-fg)]/75 hover:text-[var(--header-fg)]"
                )}
                style={{ fontSize: "1.05rem", letterSpacing: "0.04em" }}
              >
                {t(key)}
                {isActive && (
                  <span
                    className="absolute -bottom-1 left-2 right-2 h-0.5 rounded-full bg-[var(--accent)]"
                    aria-hidden="true"
                    style={{
                      animation: "scaleX 0.2s ease",
                      transformOrigin: "center",
                    }}
                  />
                )}
              </Link>
            );
          })}
        </nav>

        {/* Toggles + botón hamburguesa */}
        <div className="flex items-center gap-3 shrink-0 ml-auto lg:ml-0">
          {/* LupaToggle: solo escritorio; en móvil aparece dentro del menú desplegable */}
          <span className="hidden lg:flex">
            <LupaToggle />
          </span>
          <LanguageToggle />
          <ThemeToggle />

          {/* Botón hamburguesa — solo móvil (<lg) */}
          <button
            type="button"
            onClick={() => setIsOpen((o) => !o)}
            aria-label={isOpen ? t("closeMenu") : t("openMenu")}
            aria-expanded={isOpen}
            aria-controls="mobile-nav"
            className={clsx(
              "flex lg:hidden items-center justify-center",
              "w-11 h-11 rounded-full border transition-colors duration-150",
              "border-[var(--border)] bg-[var(--bg-card)]",
              "hover:bg-[var(--bg-card-hover)] hover:border-[var(--accent)]",
              "focus-visible:outline focus-visible:outline-2 focus-visible:outline-[var(--accent)]"
            )}
          >
            {isOpen ? <X size={20} /> : <Menu size={20} />}
          </button>
        </div>
      </div>

      {/* ── Menú desplegable móvil ──────────────────────────────────────── */}
      {isOpen && (
        <div
          id="mobile-nav"
          className="lg:hidden border-t"
          style={{
            background: "var(--header-bg)",
            borderColor: "var(--header-border)",
          }}
        >
          <nav
            className="max-w-screen-2xl mx-auto px-4 py-2 flex flex-col"
            aria-label="Navegación móvil"
          >
            {navKeys.map((key) => {
              const href = `/${locale}/${key}`;
              const isActive =
                pathname === href || pathname.startsWith(href + "/");
              return (
                <Link
                  key={key}
                  href={href}
                  onClick={() => setIsOpen(false)}
                  className={clsx(
                    "py-3 px-3 font-display font-semibold rounded-md transition-colors duration-150",
                    "focus-visible:outline focus-visible:outline-2 focus-visible:outline-[var(--accent)]",
                    isActive
                      ? "text-[var(--accent)]"
                      : "text-[var(--header-fg)]/75 hover:text-[var(--header-fg)]"
                  )}
                  style={{ fontSize: "1.05rem", letterSpacing: "0.04em" }}
                >
                  {t(key)}
                </Link>
              );
            })}

            {/* LupaToggle al pie del menú móvil */}
            <div
              className="pt-3 pb-2 px-3 mt-2 border-t"
              style={{ borderColor: "var(--header-border)" }}
            >
              <LupaToggle />
            </div>
          </nav>
        </div>
      )}
    </header>
  );
}

SectionHeader.displayName = "SectionHeader";
