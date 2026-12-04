"use client";

import { useState, type FormEvent } from "react";
import Link from "next/link";
import { useRouter, useSearchParams } from "next/navigation";
import { useLocale, useTranslations } from "next-intl";
import { SectionHeader } from "@/components/common/SectionHeader";
import { Card } from "@/components/common/Card";
import { Button } from "@/components/common/Button";
import { TurnstileWidget } from "@/components/auth/TurnstileWidget";
import { login } from "@/lib/auth/api";
import { ApiError } from "@/lib/api/client";
import { PasswordInput } from "@/components/auth/PasswordInput";

// Site key inyectada en build por Next (NEXT_PUBLIC_*). Si no está definida
// no se monta el widget y se envía captcha_token: "" — el backend en local
// corre con CAPTCHA_PROVIDER=none. En producción el provider es turnstile y
// rechaza el token vacío, así que esto no es una vía para saltarse el captcha.
const TURNSTILE_SITE_KEY = process.env.NEXT_PUBLIC_TURNSTILE_SITE_KEY;

function extractDetail(err: unknown, fallback: string): string {
  if (err instanceof ApiError) {
    try {
      const parsed = JSON.parse(err.message) as { detail?: unknown };
      if (typeof parsed.detail === "string") return parsed.detail;
    } catch {
      /* body wasn't JSON */
    }
  }
  return fallback;
}

export default function LoginPage() {
  const t = useTranslations("auth.login");
  const tErrors = useTranslations("auth.errors");
  const locale = useLocale();
  const router = useRouter();
  const searchP = useSearchParams();
  const redirectTo = searchP.get("redirect") || `/${locale}/modelos`;
  const resetDone = searchP.get("reset") === "1";
  const verifiedDone = searchP.get("verified") === "1";

  const [email, setEmail] = useState("");
  const [password, setPassword] = useState("");

  // null = aún sin token (botón deshabilitado). "" = no hay captcha (sin site key).
  const [captchaToken, setCaptchaToken] = useState<string | null>(
    TURNSTILE_SITE_KEY ? null : ""
  );
  const [captchaResetSignal, setCaptchaResetSignal] = useState(0);
  const [captchaLoadError, setCaptchaLoadError] = useState(false);

  const [error, setError] = useState<string | null>(null);
  const [isPending, setIsPending] = useState(false);

  async function handleSubmit(e: FormEvent) {
    e.preventDefault();
    setError(null);
    setIsPending(true);
    try {
      await login(email, password, captchaToken ?? "");
      router.push(redirectTo);
    } catch (err) {
      // El fallo más común aquí es una contraseña mal escrita (401), no un
      // problema de captcha — pero el token de Turnstile es de un solo uso
      // en cualquier caso, así que se resetea ante CUALQUIER error o el
      // siguiente intento mandaría un token ya gastado.
      setCaptchaToken(TURNSTILE_SITE_KEY ? null : "");
      setCaptchaResetSignal((n) => n + 1);

      if (err instanceof ApiError && err.status === 400) {
        setError(t("captchaError"));
      } else if (err instanceof ApiError && err.status === 429) {
        if (err.retryAfterSeconds != null) {
          const releaseTime = new Intl.DateTimeFormat(locale, {
            hour: "2-digit",
            minute: "2-digit",
          }).format(new Date(Date.now() + err.retryAfterSeconds * 1000));
          setError(t("rateLimitedWithTime", { time: releaseTime }));
        } else {
          setError(t("rateLimited"));
        }
      } else {
        setError(extractDetail(err, tErrors("loginFailed")));
      }
    } finally {
      setIsPending(false);
    }
  }

  const registerHref =
    redirectTo === `/${locale}/modelos`
      ? `/${locale}/registro`
      : `/${locale}/registro?redirect=${encodeURIComponent(redirectTo)}`;

  return (
    <main className="relative w-full min-h-screen">
      <SectionHeader />
      <div className="max-w-md mx-auto px-6 py-16">
        <Card padding="md" className="space-y-5">
          <h1 className="font-display text-2xl font-bold text-[var(--text-primary)]">
            {t("title")}
          </h1>

          {resetDone && (
            <p
              className="text-xs rounded-md px-3 py-2 bg-[var(--accent-soft)]"
              style={{ color: "var(--accent)" }}
            >
              {t("resetSuccess")}
            </p>
          )}

          {verifiedDone && (
            <p
              className="text-xs rounded-md px-3 py-2 bg-[var(--accent-soft)]"
              style={{ color: "var(--accent)" }}
            >
              {t("verifiedSuccess")}
            </p>
          )}

          <form onSubmit={handleSubmit} className="space-y-4">
            <div className="space-y-1.5">
              <label
                htmlFor="login-email"
                className="block text-xs text-[var(--text-muted)] font-ui"
              >
                {t("email")}
              </label>
              <input
                id="login-email"
                type="email"
                required
                autoComplete="email"
                value={email}
                onChange={(e) => setEmail(e.target.value)}
                className="w-full px-3 py-2 rounded-md text-sm font-ui bg-[var(--bg-card)] border border-[var(--border)] text-[var(--text-primary)] focus:outline-none focus:border-[var(--accent)] transition-colors"
              />
            </div>

            <div className="space-y-1.5">
              <label
                htmlFor="login-password"
                className="block text-xs text-[var(--text-muted)] font-ui"
              >
                {t("password")}
              </label>
              <PasswordInput
                id="login-password"
                required
                autoComplete="current-password"
                value={password}
                onChange={(e) => setPassword(e.target.value)}
                className="w-full px-3 py-2 rounded-md text-sm font-ui bg-[var(--bg-card)] border border-[var(--border)] text-[var(--text-primary)] focus:outline-none focus:border-[var(--accent)] transition-colors"
              />
            </div>

            {TURNSTILE_SITE_KEY && (
              <TurnstileWidget
                siteKey={TURNSTILE_SITE_KEY}
                onToken={setCaptchaToken}
                resetSignal={captchaResetSignal}
                onLoadError={() => setCaptchaLoadError(true)}
              />
            )}

            {captchaLoadError && (
              <p className="text-xs" style={{ color: "var(--danger)" }}>
                {tErrors("captchaLoadError")}
              </p>
            )}

            {error && (
              <p className="text-xs" style={{ color: "var(--danger)" }}>
                {error}
              </p>
            )}

            <Button
              type="submit"
              variant="primary"
              size="lg"
              className="w-full"
              disabled={isPending || captchaToken === null}
              loading={isPending}
            >
              {isPending ? t("submitting") : t("submit")}
            </Button>
          </form>

          <div className="space-y-1 text-center">
            <p className="text-xs text-[var(--text-muted)]">
              {t("noAccount")}{" "}
              <Link
                href={registerHref}
                className="font-semibold text-[var(--accent)] hover:underline"
              >
                {t("registerLink")}
              </Link>
            </p>
            <p className="text-xs text-[var(--text-muted)]">
              <Link
                href={`/${locale}/recuperar`}
                className="font-semibold text-[var(--accent)] hover:underline"
              >
                {t("forgotLink")}
              </Link>
            </p>
          </div>
        </Card>
      </div>
    </main>
  );
}
