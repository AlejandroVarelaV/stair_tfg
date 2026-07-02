"use client";

import { useState, useEffect } from "react";
import { useTranslations } from "next-intl";
import { Mail } from "lucide-react";
import { clsx } from "clsx";

const ICON_SIZE = 20;

// Brand SVG icons — paths from SimpleIcons (MIT). fill="currentColor" inherits theme color.

function LinkedInIcon() {
  return (
    <svg width={ICON_SIZE} height={ICON_SIZE} viewBox="0 0 24 24" fill="currentColor" aria-hidden="true">
      <path d="M20.447 20.452h-3.554v-5.569c0-1.328-.027-3.037-1.852-3.037-1.853 0-2.136 1.445-2.136 2.939v5.667H9.351V9h3.414v1.561h.046c.477-.9 1.637-1.85 3.37-1.85 3.601 0 4.267 2.37 4.267 5.455v6.286zM5.337 7.433c-1.144 0-2.063-.926-2.063-2.065 0-1.138.92-2.063 2.063-2.063 1.14 0 2.064.925 2.064 2.063 0 1.139-.925 2.065-2.064 2.065zm1.782 13.019H3.555V9h3.564v11.452zM22.225 0H1.771C.792 0 0 .774 0 1.729v20.542C0 23.227.792 24 1.771 24h20.451C23.2 24 24 23.227 24 22.271V1.729C24 .774 23.2 0 22.222 0h.003z" />
    </svg>
  );
}

function InstagramIcon() {
  return (
    <svg width={ICON_SIZE} height={ICON_SIZE} viewBox="0 0 24 24" fill="currentColor" aria-hidden="true">
      <path d="M12 0C8.74 0 8.333.015 7.053.072 5.775.132 4.905.333 4.14.63c-.789.306-1.459.717-2.126 1.384S.935 3.35.63 4.14C.333 4.905.131 5.775.072 7.053.012 8.333 0 8.74 0 12c0 3.259.014 3.668.072 4.948.058 1.277.26 2.148.558 2.913.306.788.717 1.459 1.384 2.126.667.666 1.336 1.079 2.126 1.384.766.296 1.636.499 2.913.558C8.333 23.988 8.74 24 12 24c3.259 0 3.668-.014 4.948-.072 1.277-.058 2.148-.26 2.913-.558.788-.306 1.459-.717 2.126-1.384.666-.667 1.079-1.335 1.384-2.126.296-.765.499-1.636.558-2.913.06-1.28.072-1.689.072-4.948 0-3.259-.014-3.667-.072-4.947-.06-1.277-.262-2.149-.558-2.913-.306-.789-.718-1.459-1.384-2.126C21.319 1.347 20.651.935 19.86.63c-.765-.297-1.636-.499-2.913-.558C15.667.012 15.26 0 12 0zm0 2.16c3.203 0 3.585.016 4.85.071 1.17.055 1.805.249 2.227.415.562.217.96.477 1.382.896.419.42.679.819.896 1.381.164.422.36 1.057.413 2.227.057 1.266.07 1.646.07 4.85s-.015 3.585-.074 4.85c-.061 1.17-.256 1.805-.421 2.227-.224.562-.479.96-.899 1.382-.419.419-.824.679-1.38.896-.42.164-1.065.36-2.235.413-1.274.057-1.649.07-4.859.07-3.211 0-3.586-.015-4.859-.074-1.171-.061-1.816-.256-2.236-.421-.569-.224-.96-.479-1.379-.899-.421-.419-.69-.824-.9-1.38-.165-.42-.359-1.065-.42-2.235-.045-1.26-.061-1.649-.061-4.844 0-3.196.016-3.586.061-4.861.061-1.17.255-1.814.42-2.234.21-.57.479-.96.9-1.381.419-.419.81-.689 1.379-.898.42-.166 1.051-.361 2.221-.421 1.275-.045 1.65-.06 4.859-.06l.045.03zm0 3.678c-3.405 0-6.162 2.76-6.162 6.162 0 3.405 2.76 6.162 6.162 6.162 3.405 0 6.162-2.76 6.162-6.162 0-3.405-2.76-6.162-6.162-6.162zM12 16c-2.21 0-4-1.79-4-4s1.79-4 4-4 4 1.79 4 4-1.79 4-4 4zm7.846-10.405c0 .795-.646 1.44-1.44 1.44-.795 0-1.44-.646-1.44-1.44 0-.794.646-1.439 1.44-1.439.793-.001 1.44.645 1.44 1.439z" />
    </svg>
  );
}

function TikTokIcon() {
  return (
    <svg width={ICON_SIZE} height={ICON_SIZE} viewBox="0 0 24 24" fill="currentColor" aria-hidden="true">
      <path d="M19.59 6.69a4.83 4.83 0 01-3.77-4.25V2h-3.45v13.67a2.89 2.89 0 01-2.88 2.5 2.89 2.89 0 01-2.89-2.89 2.89 2.89 0 012.89-2.89c.28 0 .54.04.79.1V9.01a6.33 6.33 0 00-.79-.05 6.34 6.34 0 00-6.34 6.34 6.34 6.34 0 006.34 6.34 6.34 6.34 0 006.33-6.34V8.69a8.18 8.18 0 004.79 1.53V6.78a4.85 4.85 0 01-1.02-.09z" />
    </svg>
  );
}

function GitHubIcon() {
  return (
    <svg width={ICON_SIZE} height={ICON_SIZE} viewBox="0 0 24 24" fill="currentColor" aria-hidden="true">
      <path d="M12 .297c-6.63 0-12 5.373-12 12 0 5.303 3.438 9.8 8.205 11.385.6.113.82-.258.82-.577 0-.285-.01-1.04-.015-2.04-3.338.724-4.042-1.61-4.042-1.61C4.422 18.07 3.633 17.7 3.633 17.7c-1.087-.744.084-.729.084-.729 1.205.084 1.838 1.236 1.838 1.236 1.07 1.835 2.809 1.305 3.495.998.108-.776.417-1.305.76-1.605-2.665-.3-5.466-1.332-5.466-5.93 0-1.31.465-2.38 1.235-3.22-.135-.303-.54-1.523.105-3.176 0 0 1.005-.322 3.3 1.23.96-.267 1.98-.399 3-.405 1.02.006 2.04.138 3 .405 2.28-1.552 3.285-1.23 3.285-1.23.645 1.653.24 2.873.12 3.176.765.84 1.23 1.91 1.23 3.22 0 4.61-2.805 5.625-5.475 5.92.42.36.81 1.096.81 2.22 0 1.606-.015 2.896-.015 3.286 0 .315.21.69.825.57C20.565 22.092 24 17.592 24 12.297c0-6.627-5.373-12-12-12" />
    </svg>
  );
}

export function Footer() {
  const t = useTranslations("footer");
  const [showComingSoon, setShowComingSoon] = useState(false);

  useEffect(() => {
    if (!showComingSoon) return;
    const id = setTimeout(() => setShowComingSoon(false), 3000);
    return () => clearTimeout(id);
  }, [showComingSoon]);

  const iconLinkClass =
    "text-[var(--text-muted)] hover:text-[var(--accent)] transition-colors duration-150";

  return (
    <footer
      className="w-full"
      style={{
        borderTop: "1px solid var(--border)",
        background: "var(--bg-card)",
      }}
    >
      <div className="max-w-screen-2xl mx-auto px-8 py-10">
        {/* Upper zone — 1 col on mobile, 3 cols on desktop */}
        <div className="grid grid-cols-1 md:grid-cols-3 gap-10 mb-8">
          {/* Col 1: Brand identity */}
          <div className="flex flex-col gap-3">
            <span
              className="font-display font-extrabold leading-none text-[var(--accent)]"
              style={{ fontSize: "1.75rem", letterSpacing: "0.02em" }}
            >
              StAIr
            </span>
            <p
              className="text-sm font-ui leading-snug"
              style={{ color: "var(--text-muted)" }}
            >
              {t("tagline")}
            </p>
            <p
              className="text-xs font-ui leading-relaxed"
              style={{ color: "var(--text-muted)", opacity: 0.75 }}
            >
              {t("udc")}
            </p>
          </div>

          {/* Col 2: Contact text links */}
          <div className="flex flex-col gap-3">
            <h3
              className="text-xs font-display font-semibold tracking-widest uppercase"
              style={{ color: "var(--text-primary)" }}
            >
              {t("contact")}
            </h3>
            <a
              href="mailto:avarela@stair-tfg.me"
              className={clsx(
                "flex items-center gap-2 text-sm font-ui transition-colors duration-150",
                "hover:text-[var(--accent)]"
              )}
              style={{ color: "var(--text-muted)" }}
            >
              <Mail size={15} aria-hidden="true" />
              avarela@stair-tfg.me
            </a>
            <a
              href="https://www.linkedin.com/in/alejandro-varela-v%C3%A1zquez-2383042b5/"
              target="_blank"
              rel="noopener noreferrer"
              className={clsx(
                "flex items-center gap-2 text-sm font-ui transition-colors duration-150",
                "hover:text-[var(--accent)]"
              )}
              style={{ color: "var(--text-muted)" }}
            >
              <LinkedInIcon />
              LinkedIn
            </a>
          </div>

          {/* Col 3: Social icon links */}
          <div className="flex flex-col gap-3">
            <h3
              className="text-xs font-display font-semibold tracking-widest uppercase"
              style={{ color: "var(--text-primary)" }}
            >
              {t("links")}
            </h3>
            <div className="flex items-center gap-5">
              <a
                href="https://www.linkedin.com/in/alejandro-varela-v%C3%A1zquez-2383042b5/"
                target="_blank"
                rel="noopener noreferrer"
                aria-label="LinkedIn"
                className={iconLinkClass}
              >
                <LinkedInIcon />
              </a>

              <a
                href="https://www.instagram.com/stair_tfg/"
                target="_blank"
                rel="noopener noreferrer"
                aria-label="Instagram"
                className={iconLinkClass}
              >
                <InstagramIcon />
              </a>

              <a
                href="https://www.tiktok.com/@stair_tfg"
                target="_blank"
                rel="noopener noreferrer"
                aria-label="TikTok"
                className={iconLinkClass}
              >
                <TikTokIcon />
              </a>

              {/* GitHub — coming soon, no href */}
              <div className="relative">
                <button
                  type="button"
                  aria-label="GitHub"
                  onClick={() => setShowComingSoon((v) => !v)}
                  className={clsx(
                    iconLinkClass,
                    "bg-transparent border-0 p-0 cursor-pointer"
                  )}
                >
                  <GitHubIcon />
                </button>
                {showComingSoon && (
                  <span
                    className="absolute -top-9 left-1/2 -translate-x-1/2 whitespace-nowrap text-xs rounded-md px-2 py-1 pointer-events-none z-10"
                    style={{
                      background: "var(--bg-card)",
                      color: "var(--text-primary)",
                      border: "1px solid var(--border)",
                      boxShadow: "0 2px 8px rgba(0,0,0,0.18)",
                    }}
                  >
                    {t("comingSoon")}
                  </span>
                )}
              </div>
            </div>
          </div>
        </div>

        {/* Divider */}
        <div
          aria-hidden="true"
          className="mb-6"
          style={{ borderTop: "1px solid var(--border)" }}
        />

        {/* Disclaimer */}
        <p
          className="text-xs font-ui leading-relaxed mb-4"
          style={{ color: "var(--text-muted)", opacity: 0.7 }}
        >
          {t("disclaimer")}
        </p>

        {/* Copyright */}
        <p
          className="text-xs font-ui text-center"
          style={{ color: "var(--text-muted)" }}
        >
          {t("copyright")}
        </p>
      </div>
    </footer>
  );
}

Footer.displayName = "Footer";
