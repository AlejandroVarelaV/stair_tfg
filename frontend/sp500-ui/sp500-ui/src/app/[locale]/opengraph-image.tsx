import { ImageResponse } from "next/og";
import { getTranslations } from "next-intl/server";
import { locales, defaultLocale, type Locale } from "@/i18n";

export const runtime = "edge";
export const alt = "StAIr";
export const size = { width: 1200, height: 630 };
export const contentType = "image/png";

export default async function Image({
  params,
}: {
  params: { locale: string };
}) {
  const locale = locales.includes(params.locale as Locale)
    ? (params.locale as Locale)
    : defaultLocale;
  const t = await getTranslations({ locale, namespace: "landing" });

  return new ImageResponse(
    (
      <div
        style={{
          width: "100%",
          height: "100%",
          display: "flex",
          flexDirection: "column",
          alignItems: "center",
          justifyContent: "center",
          backgroundColor: "#080c10",
          padding: "80px",
        }}
      >
        <div style={{ display: "flex", fontSize: 160, fontWeight: 800 }}>
          <span style={{ color: "#10b981" }}>St</span>
          <span style={{ color: "#e8eef4" }}>AI</span>
          <span style={{ color: "#10b981" }}>r</span>
        </div>
        <div
          style={{
            display: "flex",
            marginTop: 24,
            fontSize: 34,
            color: "#8a97a6",
            maxWidth: 900,
            textAlign: "center",
          }}
        >
          {t("tagline")}
        </div>
      </div>
    ),
    { ...size }
  );
}
