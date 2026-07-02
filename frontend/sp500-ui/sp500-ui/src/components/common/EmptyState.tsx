import Image from "next/image";
import { type ReactNode } from "react";
import { Inbox } from "lucide-react";
import { clsx } from "clsx";

interface EmptyStateProps {
  title?: string;
  description?: string;
  children?: ReactNode;
  className?: string;
  imageSrc?: string;
}

export function EmptyState({
  title = "Sin datos",
  description = "No hay información disponible en este momento.",
  children,
  className,
  imageSrc = "/illustrations/icarus-sky.png",
}: EmptyStateProps) {
  return (
    <div
      className={clsx(
        "flex flex-col items-center justify-center gap-5 py-12 px-6 text-center",
        className
      )}
    >
      <div className="relative w-56 h-40 rounded-md overflow-hidden border border-[var(--border)]">
        {/* Icono fallback */}
        <Inbox
          size={48}
          className="absolute inset-0 m-auto text-[var(--text-muted)] opacity-50"
          aria-hidden="true"
        />
        <Image
          src={imageSrc}
          alt=""
          fill
          className="object-cover relative z-10"
          onError={(e) => {
            (e.target as HTMLImageElement).style.display = "none";
          }}
        />
      </div>
      <div className="space-y-1">
        <p className="font-ui font-semibold text-[var(--text-primary)]">{title}</p>
        <p className="text-sm text-[var(--text-muted)] max-w-sm">{description}</p>
      </div>
      {children}
    </div>
  );
}

EmptyState.displayName = "EmptyState";
