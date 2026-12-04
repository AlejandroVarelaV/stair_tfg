"use client";

import { useState, type FormEvent } from "react";
import Link from "next/link";
import { useRouter, useSearchParams } from "next/navigation";
import { useLocale, useTranslations } from "next-intl";
import { SectionHeader } from "@/components/common/SectionHeader";
import { Card } from "@/components/common/Card";
import { Button } from "@/components/common/Button";
import { TurnstileWidget } from "@/components/auth/TurnstileWidget";
import { register } from "@/lib/auth/api";
import { ApiError } from "@/lib/api/client";
import { PasswordInput } from "@/components/auth/PasswordInput";

// Site key inyectada en build por Next (NEXT_PUBLIC_*). Si no está definida
// no se monta el widget y se envía captcha_token: "" — el backend en local
// corre con CAPTCHA_PROVIDER=none. En producción el provider es turnstile y
// rechaza el token vacío, así que esto no es una vía para saltarse el captcha.
const TURNSTILE_SITE_KEY = process.env.NEXT_PUBLIC_TURNSTILE_SITE_KEY;

export default function RegistroPage() {
  const t = useTranslations("auth.register");
  const tErrors = useTranslations("auth.errors");
  const locale = useLocale();
  const router = useRouter();
  const searchP = useSearchParams();
  const redirectTo = searchP.get("redirect") || `/${locale}/modelos`;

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
      await register(email, password, captchaToken ?? "");
    } catch (err) {
      // El backend actual ya no emite 409 (/register responde siempre 202,
      // exista o no el email) — esta rama se conserva solo por
      // compatibilidad hacia atrás, por si se hiciera rollback a una
      // versión del backend que sí lo devolvía. En ese caso, un 409 (email
      // ya existe) debe tratarse igual que un alta correcta: no debe
      // delatar que la cuenta ya existía. Solo un fallo real (captcha, red,
      // 5xx) muestra error — el detail del backend no debe pintarse tal
      // cual, delataría lo mismo.
      if (!(err instanceof ApiError && err.status === 409)) {
        // El token de Turnstile es de un solo uso: se resetea ANTES de
        // cualquier otra rama, igual que en login — el siguiente intento
        // mandaría un token ya gastado si no.
        setCaptchaToken(TURNSTILE_SITE_KEY ? null : "");
        setCaptchaResetSignal((n) => n + 1);

        if (err instanceof ApiError && err.status === 400) {
          setError(t("captchaError"));
        } else {
          setError(tErrors("registerFailed"));
        }
        setIsPending(false);
        return;
      }
    }
    // El código de verificación se pide desde /verificar, con su propio
    // captcha: no hay auto-login ni envío automático aquí.
    router.push(`/${locale}/verificar?redirect=${encodeURIComponent(redirectTo)}`);
  }

  const loginHref =
    redirectTo === `/${locale}/modelos`
      ? `/${locale}/login`
      : `/${locale}/login?redirect=${encodeURIComponent(redirectTo)}`;

  return (
    <main className="relative w-full min-h-screen">
      <SectionHeader />
      <div className="max-w-md mx-auto px-6 py-16">
        <Card padding="md" className="space-y-5">
          <h1 className="font-display text-2xl font-bold text-[var(--text-primary)]">
            {t("title")}
          </h1>

          <form onSubmit={handleSubmit} className="space-y-4">
            <div className="space-y-1.5">
              <label
                htmlFor="register-email"
                className="block text-xs text-[var(--text-muted)] font-ui"
              >
                {t("email")}
              </label>
              <input
                id="register-email"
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
                htmlFor="register-password"
                className="block text-xs text-[var(--text-muted)] font-ui"
              >
                {t("password")}
              </label>
              <PasswordInput
                id="register-password"
                required
                minLength={8}
                maxLength={72}
                autoComplete="new-password"
                value={password}
                onChange={(e) => setPassword(e.target.value)}
                className="w-full px-3 py-2 rounded-md text-sm font-ui bg-[var(--bg-card)] border border-[var(--border)] text-[var(--text-primary)] focus:outline-none focus:border-[var(--accent)] transition-colors"
              />
              <p className="text-[10px] text-[var(--text-muted)]">
                {t("passwordHint")}
              </p>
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

            <p className="text-[10px] text-[var(--text-muted)]">
              {t.rich("legalNotice", {
                terms: (chunks) => (
                  <Link
                    href={`/${locale}/terminos`}
                    target="_blank"
                    rel="noopener noreferrer"
                    className="font-semibold text-[var(--accent)] hover:underline"
                  >
                    {chunks}
                  </Link>
                ),
                privacy: (chunks) => (
                  <Link
                    href={`/${locale}/privacidad`}
                    target="_blank"
                    rel="noopener noreferrer"
                    className="font-semibold text-[var(--accent)] hover:underline"
                  >
                    {chunks}
                  </Link>
                ),
              })}
            </p>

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

          <p className="text-xs text-[var(--text-muted)] text-center">
            {t("haveAccount")}{" "}
            <Link
              href={loginHref}
              className="font-semibold text-[var(--accent)] hover:underline"
            >
              {t("loginLink")}
            </Link>
          </p>
        </Card>
      </div>
    </main>
  );
}
