"use client";

import { useTranslations } from "next-intl";
import { MarketCluster } from "@/components/actualidad/MarketCluster";
import { SpyPriceChart } from "@/components/landing/SpyPriceChart";
import { NewsColumn } from "@/components/actualidad/NewsColumn";
import { VideoEmbed } from "@/components/landing/VideoEmbed";

export function MarketSectionClient() {
  const t = useTranslations("landing");
  return (
    <div
      className="grid grid-cols-1 lg:grid-cols-[260px_1fr_320px] gap-4 w-full"
    >
      {/* columna izquierda — burbujas */}
      <div className="flex flex-col items-center lg:items-start justify-start overflow-hidden">
        <MarketCluster ticker="SPY" />
      </div>

      {/* columna central — gráfico SPY + vídeo (VideoEmbed devuelve null si ID vacío) */}
      <div className="flex flex-col gap-4" style={{ alignSelf: "start" }}>
        <div
          className="flex flex-col gap-4"
          style={{
            background: "var(--card)",
            border: "1px solid var(--border)",
            borderRadius: 12,
            padding: "16px",
            boxShadow: "0 0 0 1px var(--border), 0 4px 24px rgba(0,0,0,0.4)",
            height: "fit-content",
          }}
        >
          <p
            style={{
              fontSize: 13,
              fontWeight: 600,
              color: "var(--muted-foreground)",
              marginBottom: 4,
              letterSpacing: "0.05em",
              textTransform: "uppercase",
            }}
          >
            {t("spyChartTitle")}
          </p>
          <SpyPriceChart />
        </div>
        <VideoEmbed />
      </div>

      {/* columna derecha — noticias */}
      <div className="flex flex-col gap-4">
        <NewsColumn ticker="SPY" />
      </div>

    </div>
  );
}
