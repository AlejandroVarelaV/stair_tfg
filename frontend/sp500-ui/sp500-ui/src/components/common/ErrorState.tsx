import Image from "next/image";
import { AlertCircle } from "lucide-react";
import { Button } from "./Button";

interface ErrorStateProps {
  title?: string;
  description?: string;
  onRetry?: () => void;
  retryLabel?: string;
}

export function ErrorState({
  title = "Ha ocurrido un error",
  description = "No se ha podido cargar la información. Por favor, inténtalo de nuevo.",
  onRetry,
  retryLabel = "Reintentar",
}: ErrorStateProps) {
  return (
    <div
      className="flex flex-col items-center justify-center gap-5 py-16 px-6 text-center"
      role="alert"
    >
      <div className="relative w-40 h-40">
        {/* Icono fallback — visible mientras la imagen no carga o no existe */}
        <AlertCircle
          size={48}
          className="absolute inset-0 m-auto text-[var(--danger)] opacity-80"
          aria-hidden="true"
        />
        <Image
          src="/illustrations/icarus-fallen.png"
          alt=""
          fill
          className="object-contain relative z-10"
          onError={(e) => {
            (e.target as HTMLImageElement).style.display = "none";
          }}
        />
      </div>
      <div className="space-y-1">
        <p className="font-ui font-semibold text-[var(--text-primary)]">{title}</p>
        <p className="text-sm text-[var(--text-muted)] max-w-sm">{description}</p>
      </div>
      {onRetry && (
        <Button variant="outline" size="sm" onClick={onRetry}>
          {retryLabel}
        </Button>
      )}
    </div>
  );
}

ErrorState.displayName = "ErrorState";
