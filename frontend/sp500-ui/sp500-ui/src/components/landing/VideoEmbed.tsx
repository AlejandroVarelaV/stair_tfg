"use client";

import { useTranslations } from "next-intl";

// Pega aquí el ID del vídeo de YouTube cuando esté grabado. Vacío = no se muestra.
// Para activar: sustituye "" por el ID real (ej. "dQw4w9WgXcQ") y redespliega.
// Con ID vacío este componente devuelve null y la landing queda exactamente igual.
const YOUTUBE_VIDEO_ID = "";

export function VideoEmbed() {
  const t = useTranslations("landing");

  if (YOUTUBE_VIDEO_ID === "") return null;

  const title = t("videoTitle");

  return (
    <div
      style={{
        background: "var(--card)",
        border: "1px solid var(--border)",
        borderRadius: 12,
        padding: "16px",
        boxShadow: "0 0 0 1px var(--border), 0 4px 24px rgba(0,0,0,0.4)",
      }}
    >
      <p
        className="font-display font-semibold mb-3"
        style={{
          fontSize: 14,
          color: "var(--text-primary)",
          letterSpacing: "0.02em",
        }}
      >
        {title}
      </p>
      {/* 16:9 responsive container — iframe fills it absolutely */}
      <div
        className="relative w-full overflow-hidden"
        style={{ paddingBottom: "56.25%", borderRadius: 8 }}
      >
        <iframe
          className="absolute inset-0 w-full h-full"
          src={`https://www.youtube.com/embed/${YOUTUBE_VIDEO_ID}`}
          title={title}
          loading="lazy"
          allow="accelerometer; autoplay; clipboard-write; encrypted-media; gyroscope; picture-in-picture; web-share"
          allowFullScreen
          style={{
            border: "1px solid var(--border)",
            borderRadius: 8,
          }}
        />
      </div>
    </div>
  );
}

VideoEmbed.displayName = "VideoEmbed";
