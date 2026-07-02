"use client";

import { useState, useEffect } from "react";
import { AnimatePresence, motion, useReducedMotion } from "framer-motion";
import { useTranslations } from "next-intl";
import { MarketSlide } from "./MarketSlide";

const INTERVAL_MS = 6000;

interface CarouselProps {
  images: string[];
}

export function Carousel({ images }: CarouselProps) {
  const t = useTranslations("landing");
  const prefersReducedMotion = useReducedMotion();
  const [index, setIndex] = useState(0);

  const slides = images.map((src, i) => ({
    src,
    alt: `${t("carouselImageAlt")} ${i + 1}`,
  }));

  useEffect(() => {
    if (prefersReducedMotion || images.length <= 1) return;
    const id = setInterval(() => {
      setIndex((i) => (i + 1) % images.length);
    }, INTERVAL_MS);
    return () => clearInterval(id);
  }, [prefersReducedMotion, images.length]);

  if (images.length === 0) return null;

  const slide = slides[index];

  return (
    <div
      className="relative w-full h-full overflow-hidden"
      style={{
        maskImage:
          "linear-gradient(to right, transparent 0%, rgba(0,0,0,0.7) 28%, rgba(0,0,0,1) 52%)",
        WebkitMaskImage:
          "linear-gradient(to right, transparent 0%, rgba(0,0,0,0.7) 28%, rgba(0,0,0,1) 52%)",
      }}
    >
      <AnimatePresence mode="popLayout">
        <motion.div
          key={slide.src}
          className="absolute inset-0"
          initial={prefersReducedMotion ? false : { opacity: 0 }}
          animate={{ opacity: 1 }}
          exit={prefersReducedMotion ? undefined : { opacity: 0 }}
          transition={{ duration: 1.2, ease: "easeInOut" }}
        >
          <MarketSlide src={slide.src} alt={slide.alt} />
        </motion.div>
      </AnimatePresence>
    </div>
  );
}

Carousel.displayName = "Carousel";
