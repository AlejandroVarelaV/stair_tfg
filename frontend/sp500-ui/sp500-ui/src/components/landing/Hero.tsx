"use client";

import { motion, useReducedMotion } from "framer-motion";
import { useTranslations } from "next-intl";
import { ArrowRight } from "lucide-react";
import { Button } from "@/components/common/Button";
import { useAppStore } from "@/lib/theme/store";

const INITIAL_DELAY = 1.0;
const STAGGER = 0.2;

const containerVariants = {
  hidden: {},
  visible: {
    transition: {
      delayChildren: INITIAL_DELAY,
      staggerChildren: STAGGER,
    },
  },
};

const itemVariants = {
  hidden: { opacity: 0, filter: "blur(14px)", y: 20 },
  visible: {
    opacity: 1,
    filter: "blur(0px)",
    y: 0,
    transition: { duration: 0.75, ease: "easeOut" },
  },
};

const logoVariants = {
  hidden: { opacity: 0, filter: "blur(34px)", y: 24 },
  visible: {
    opacity: 1,
    filter: "blur(0px)",
    y: 0,
    transition: { duration: 1.3, ease: [0.2, 0.8, 0.2, 1] as const },
  },
};

const itemInstant = { hidden: {}, visible: {} };

export function Hero() {
  const t = useTranslations("landing");
const prefersReducedMotion = useReducedMotion();
  const theme = useAppStore((s) => s.theme);

  const item = prefersReducedMotion ? itemInstant : itemVariants;
  const logo = prefersReducedMotion ? itemInstant : logoVariants;

  const aiColor = theme === "dark" ? "#ffffff" : "#000000";

  return (
    <motion.section
      className="flex flex-col justify-center h-full px-10 lg:px-16 xl:px-20"
      variants={containerVariants}
      initial="hidden"
      animate="visible"
    >
      {/* 1. Tagline — reads first, suspense ends at the logo */}
      <motion.p
        variants={item}
        className="font-ui text-[var(--text-primary)] leading-relaxed mb-4"
        style={{
          fontSize: "clamp(1rem, 1.8vw, 1.25rem)",
          maxWidth: "38ch",
          opacity: 0.85,
        }}
      >
        {t("tagline")}
      </motion.p>

      {/* 2. StAIr — climax, strong blur, slower focus. This IS the h1: it's the
          visually dominant element of the page. The description is real,
          visible text (not aria-label — Google doesn't index that, and it
          would clobber the accessible name if the wordmark span were left
          visible too). */}
      <motion.h1 variants={logo} className="mb-10">
        <span
          className="font-display text-[var(--accent)] block"
          style={{
            fontSize: "clamp(5rem, 12vw, 11rem)",
            letterSpacing: "0.01em",
            lineHeight: 0.95,
            fontWeight: 800,
          }}
        >
          St<span style={{ color: aiColor }}>AI</span>r
        </span>
        <span
          className="font-ui text-[var(--text-primary)] block mt-3"
          style={{
            fontSize: "clamp(1.1rem, 2.2vw, 1.5rem)",
            fontWeight: 600,
            maxWidth: "44ch",
          }}
        >
          {t("heroHeading")}
        </span>
      </motion.h1>

      {/* 3. CTA buttons — both primary, Tutorial left, Pase directo right */}
      <motion.div variants={item} className="flex items-center gap-4 flex-wrap">
<Button
          variant="primary"
          size="lg"
          rightIcon={<ArrowRight size={18} />}
          onClick={() => {
            const el = document.getElementById("about");
            if (!el) return;
            // Valor ajustado empíricamente: About ya aporta su propio padding
            // superior (py-16), así que un offset igual a la altura de la
            // cabecera (96px) sumaba ambas separaciones y dejaba asomar el
            // borde inferior de la sección anterior.
            const offset = 48;
            const top = el.getBoundingClientRect().top + window.scrollY - offset;
            window.scrollTo({ top, behavior: "smooth" });
          }}
        >
          {t("exploreBtn")}
        </Button>
      </motion.div>
    </motion.section>
  );
}

Hero.displayName = "Hero";
