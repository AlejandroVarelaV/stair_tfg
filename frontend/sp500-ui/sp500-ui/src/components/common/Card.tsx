import { type ReactNode, forwardRef } from "react";
import { clsx } from "clsx";

export type CardVariant = "default" | "marble";
export type CardPadding = "none" | "sm" | "md" | "lg";

interface CardProps extends React.HTMLAttributes<HTMLDivElement> {
  variant?: CardVariant;
  padding?: CardPadding;
  children: ReactNode;
}

const paddings: Record<CardPadding, string> = {
  none: "",
  sm:   "p-3",
  md:   "p-5",
  lg:   "p-8",
};

export const Card = forwardRef<HTMLDivElement, CardProps>(
  ({ variant = "default", padding = "md", className, children, ...rest }, ref) => {
    return (
      <div
        ref={ref}
        className={clsx(
          "rounded-md transition-colors duration-200",
          "bg-[var(--bg-card)] border border-[var(--border)]",
          "hover:bg-[var(--bg-card-hover)]",
          paddings[padding],
          variant === "marble" && [
            "relative overflow-hidden",
            "shadow-[inset_0_1px_0_rgba(255,255,255,0.06),inset_0_-1px_0_rgba(0,0,0,0.15)]",
            "before:absolute before:inset-0 before:rounded-md",
            "before:bg-[radial-gradient(ellipse_at_top_left,var(--accent-soft),transparent_60%)]",
            "before:pointer-events-none",
          ],
          className
        )}
        {...rest}
      >
        {children}
      </div>
    );
  }
);

Card.displayName = "Card";
