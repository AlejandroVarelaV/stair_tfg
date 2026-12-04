"use client";

import { type ReactNode } from "react";
import { MotionConfig, motion } from "framer-motion";

interface RevealOnViewProps {
  /** Posición en la rejilla — escalona la entrada. */
  index?: number;
  className?: string;
  role?: string;
  children: ReactNode;
}

// Retardo máximo acotado: una tarjeta lejana en la rejilla no debe esperar
// segundos al hacer scroll hasta ella.
const STEP_S = 0.07;
const MAX_STEPS = 6;

/**
 * Entrada escalonada la primera vez que el elemento entra en el viewport;
 * después queda quieto (viewport.once). Con prefers-reduced-motion,
 * reducedMotion="user" anula el desplazamiento y deja solo el fundido.
 */
export function RevealOnView({ index = 0, className, role, children }: RevealOnViewProps) {
  return (
    <MotionConfig reducedMotion="user">
      <motion.div
        role={role}
        className={className}
        initial={{ opacity: 0, y: 16 }}
        whileInView={{ opacity: 1, y: 0 }}
        viewport={{ once: true, amount: 0.15 }}
        transition={{
          duration: 0.45,
          ease: "easeOut",
          delay: Math.min(index, MAX_STEPS) * STEP_S,
        }}
      >
        {children}
      </motion.div>
    </MotionConfig>
  );
}

RevealOnView.displayName = "RevealOnView";
