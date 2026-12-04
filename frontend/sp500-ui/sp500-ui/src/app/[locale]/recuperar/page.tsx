"use client";

import { useState, type FormEvent } from "react";
import Link from "next/link";
import { useRouter } from "next/navigation";
import { useLocale, useTranslations } from "next-intl";
import { SectionHeader } from "@/components/common/SectionHeader";
import { Card } from "@/components/common/Card";
import { Button } from "@/components/common/Button";
import { TurnstileWidget } from "@/components/auth/TurnstileWidget";
import { PasswordInput } from "@/components/auth/PasswordInput";
import { requestPasswordReset, confirmPasswordReset } from "@/lib/auth/api";

// Site key inyectada en build por Next (NEXT_PUBLIC_*). Si no está definida
// no se monta el widget y se envía captcha_token: "" — el backend en local
// corre con CAPTCHA_PROVIDER=none. En producción el provider es turnstile y
// rechaza el token vacío, así que esto no es una vía para saltarse el captcha.
const TURNSTILE_SITE_KEY = process.env.NEXT_PUBLIC_TURNSTILE_SITE_KEY;

type Phase = "request" | "confirm";

export default function RecuperarPage() {
  const t = useTranslations("auth.passwordReset");
  // Reutiliza las claves ya existentes: auth.login.noAccount / registerLink
  // son el equivalente de auth.register.haveAccount / loginLink.
  const tLogin = useTranslations("auth.login");
  const tErrors = useTranslations("auth.errors");
  const locale = useLocale();
  const router = useRouter();

  const [phase, setPhase] = useState<Phase>("request");

  const [email, setEmail] = useState("");
  const [code, setCode] = useState("");
  const [password, setPassword] = useState("");

  // null = aún sin token (botón deshabilitado). "" = no hay captcha (sin site key).
  const [captchaToken, setCaptchaToken] = useState<string | null>(
    TURNSTILE_SITE_KEY ? null : ""
  );
  const [captchaResetSignal, setCaptchaResetSignal] = useState(0);
  const [captchaLoadError, setCaptchaLoadError] = useState(false);

  const [error, setError] = useState<string | null>(null);
  const [isPending, setIsPending] = useState(false);

  async function handleRequest(e: FormEvent) {
    e.preventDefault();
    setError(null);
    setIsPending(true);
    try {
      await requestPasswordReset(email, captchaToken ?? "");
      // La respuesta es siempre 202: se pasa a la fase 2 exista el email o no.
      setPhase("confirm");
    } catch {
      // El único fallo posible aquí es un 400 de captcha inválido. Se resetea
      // el widget (tokens de un solo uso) y se permanece en la fase 1.
      setCaptchaToken(TURNSTILE_SITE_KEY ? null : "");
      setCaptchaResetSignal((n) => n + 1);
      setError(t("requestError"));
    } finally {
      setIsPending(false);
    }
  }

  async function handleConfirm(e: FormEvent) {
    e.preventDefault();
    setError(null);
    setIsPending(true);
    try {
      await confirmPasswordReset(email, code, password);
      router.push(`/${locale}/login?reset=1`);
    } catch {
      // 400 genérico: código equivocado, caducado, ya usado o intentos
      // agotados son indistinguibles a propósito. Un solo mensaje.
      setError(t("errorGeneric"));
    } finally {
      setIsPending(false);
    }
  }

  function backToRequest() {
    setPhase("request");
    setCode("");
    setPassword("");
    setError(null);
    setCaptchaToken(TURNSTILE_SITE_KEY ? null : "");
  }

  const inputClass =
    "w-full px-3 py-2 rounded-md text-sm font-ui bg-[var(--bg-card)] border border-[var(--border)] text-[var(--text-primary)] focus:outline-none focus:border-[var(--accent)] transition-colors";

  return (
    <main className="relative w-full min-h-screen">
      <SectionHeader />
      <div className="max-w-md mx-auto px-6 py-16">
        <Card padding="md" className="space-y-5">
          <h1 className="font-display text-2xl font-bold text-[var(--text-primary)]">
            {t("title")}
          </h1>

          {phase === "request" ? (
            <form onSubmit={handleRequest} className="space-y-4">
              <div className="space-y-1.5">
                <label
                  htmlFor="reset-email"
                  className="block text-xs text-[var(--text-muted)] font-ui"
                >
                  {t("email")}
                </label>
                <input
                  id="reset-email"
                  type="email"
                  required
                  autoComplete="email"
                  value={email}
                  onChange={(e) => setEmail(e.target.value)}
                  className={inputClass}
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
                {isPending ? t("submittingRequest") : t("submitRequest")}
              </Button>

              <p className="text-xs text-[var(--text-muted)] text-center">
                <Link
                  href={`/${locale}/login`}
                  className="font-semibold text-[var(--accent)] hover:underline"
                >
                  {t("backToLogin")}
                </Link>
              </p>
            </form>
          ) : (
            <form onSubmit={handleConfirm} className="space-y-4">
              <p className="text-xs text-[var(--text-muted)]">{t("codeSent")}</p>

              <div className="space-y-1.5">
                <label
                  htmlFor="reset-code"
                  className="block text-xs text-[var(--text-muted)] font-ui"
                >
                  {t("code")}
                </label>
                <input
                  id="reset-code"
                  type="text"
                  required
                  inputMode="numeric"
                  maxLength={6}
                  autoComplete="one-time-code"
                  value={code}
                  onChange={(e) =>
                    setCode(e.target.value.replace(/\D/g, "").slice(0, 6))
                  }
                  className={inputClass}
                />
                <p className="text-[10px] leading-relaxed text-[var(--text-muted)]">
                  {t("unsubscribeWarning")}
                </p>
              </div>

              <div className="space-y-1.5">
                <label
                  htmlFor="reset-password"
                  className="block text-xs text-[var(--text-muted)] font-ui"
                >
                  {t("newPassword")}
                </label>
                <PasswordInput
                  id="reset-password"
                  required
                  minLength={8}
                  maxLength={72}
                  autoComplete="new-password"
                  value={password}
                  onChange={(e) => setPassword(e.target.value)}
                  className={inputClass}
                />
                <p className="text-[10px] text-[var(--text-muted)]">
                  {t("passwordHint")}
                </p>
              </div>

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
                disabled={isPending}
                loading={isPending}
              >
                {isPending ? t("submittingConfirm") : t("submitConfirm")}
              </Button>

              <div className="space-y-1 text-center">
                <p className="text-xs text-[var(--text-muted)]">
                  <button
                    type="button"
                    onClick={backToRequest}
                    className="font-semibold text-[var(--accent)] hover:underline"
                  >
                    {t("backToRequest")}
                  </button>
                </p>
                <p className="text-xs text-[var(--text-muted)]">
                  {tLogin("noAccount")}{" "}
                  <Link
                    href={`/${locale}/registro`}
                    className="font-semibold text-[var(--accent)] hover:underline"
                  >
                    {tLogin("registerLink")}
                  </Link>
                </p>
              </div>
            </form>
          )}
        </Card>
      </div>
    </main>
  );
}
