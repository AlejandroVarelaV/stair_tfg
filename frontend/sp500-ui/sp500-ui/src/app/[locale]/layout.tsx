import type { Metadata } from "next";
import { Plus_Jakarta_Sans, Syne, Inter } from "next/font/google";
import { NextIntlClientProvider } from "next-intl";
import { getMessages } from "next-intl/server";
import "../globals.css";
import Script from "next/script";
import { QueryProvider } from "@/lib/api/QueryProvider";
import { themeSyncScriptContent } from "@/lib/theme/ThemeSyncScript";
import { ThemeSyncer } from "@/lib/theme/ThemeSyncer";
import { Footer } from "@/components/common/Footer";

const jakarta = Plus_Jakarta_Sans({
  subsets: ["latin-ext"],
  weight: ["300", "400", "500", "600", "700"],
  variable: "--font-ui",
  display: "swap",
});

const syne = Syne({
  subsets: ["latin-ext"],
  weight: ["500", "600", "700", "800"],
  variable: "--font-display",
  display: "swap",
});

const inter = Inter({
  subsets: ["latin-ext"],
  weight: ["400", "500", "600"],
  variable: "--font-mono",
  display: "swap",
});

export const metadata: Metadata = {
  title: "StAIr — Plataforma de análisis financiero S&P 500",
  description:
    "Predicciones, backtest y análisis de modelos para el índice S&P 500",
};

export default async function LocaleLayout({
  children,
  params,
}: {
  children: React.ReactNode;
  params: { locale: string };
}) {
  const messages = await getMessages();

  return (
    <html
      lang={params.locale}
      className={`${jakarta.variable} ${syne.variable} ${inter.variable}`}
      suppressHydrationWarning
    >
      <body>
        <Script
          id="theme-sync"
          strategy="beforeInteractive"
          dangerouslySetInnerHTML={{ __html: themeSyncScriptContent }}
        />
        <NextIntlClientProvider messages={messages}>
          <ThemeSyncer />
          <QueryProvider>{children}</QueryProvider>
          <Footer />
        </NextIntlClientProvider>
      </body>
    </html>
  );
}
