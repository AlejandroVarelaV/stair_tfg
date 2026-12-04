"use client";

import { useEffect, useState, type FormEvent } from "react";
import Link from "next/link";
import { useRouter, useSearchParams } from "next/navigation";
import { useLocale, useTranslations } from "next-intl";
import { SectionHeader } from "@/components/common/SectionHeader";
import { Card } from "@/components/common/Card";
import { Button } from "@/components/common/Button";
import { TurnstileWidget } from "@/components/auth/TurnstileWidget";
import { useAuthStore } from "@/lib/auth/store";
import { requestEmailVerification, confirmEmailVerification } from "@/lib/auth/api";

// Site key inyectada en build por Next (NEXT_PUBLIC_*). Si no está definida
// no se monta el widget y se envía captcha_token: "" — el backend en local
// corre con CAPTCHA_PROVIDER=none. En producción el provider es turnstile y
// rechaza el token vacío, así que esto no es una vía para saltarse el captcha.
const TURNSTILE_SITE_KEY = process.env.NEXT_PUBLIC_TURNSTILE_SITE_KEY;

const RESEND_COOLDOWN_SEC = 60;

type Phase = "request" | "confirm";
type ResendState = "idle" | "pending" | "cooldown";

/** Evita redirección abierta: solo rutas internas ("/…", nunca "//…"). */
function safeDestination(raw: string | null, fallback: string): string {
  return raw && raw.startsWith("/") && !raw.startsWith("//") ? raw : fallback;
}

export default function VerificarPage() {
  const t = useTranslations("auth.emailVerification");
  // Reutiliza auth.login.forgotLink: quien llega aquí y descubre que la
  // cuenta ya existía necesita la misma salida hacia /recuperar.
  const tLogin = useTranslations("auth.login");
  const tErrors = useTranslations("auth.errors");
  const locale = useLocale();
  const router = useRouter();
  const search = useSearchParams();

  const destination = safeDestination(search.get("redirect"), `/${locale}/modelos`);

  const [phase, setPhase] = useState<Phase>("request");

  const [email, setEmail] = useState("");
  const [code, setCode] = useState("");

  // null = aún sin token (botón deshabilitado). "" = no hay captcha (sin site key).
  const [captchaToken, setCaptchaToken] = useState<string | null>(
    TURNSTILE_SITE_KEY ? null : ""
  );
  const [captchaResetSignal, setCaptchaResetSignal] = useState(0);
  const [captchaLoadError, setCaptchaLoadError] = useState(false);

  const [requestError, setRequestError] = useState<string | null>(null);
  const [confirmError, setConfirmError] = useState<string | null>(null);
  const [isPending, setIsPending] = useState(false);

  // El cooldown de cliente sobrevive al ir y volver entre fases (por eso
  // vive aquí, no dentro de backToRequest): "pedir otro código" no debe
  // reactivar el botón antes de que pasen 60s desde el último envío real.
  const [resendState, setResendState] = useState<ResendState>("idle");
  const [secondsLeft, setSecondsLeft] = useState(0);
  const [hasSent, setHasSent] = useState(false);

  useEffect(() => {
    if (resendState !== "cooldown") return;
    if (secondsLeft <= 0) {
      setResendState("idle");
      return;
    }
    const id = setTimeout(() => setSecondsLeft((s) => s - 1), 1000);
    return () => clearTimeout(id);
  }, [resendState, secondsLeft]);

  async function handleRequest(e: FormEvent) {
    e.preventDefault();
    setRequestError(null);
    setResendState("pending");
    try {
      await requestEmailVerification(email, captchaToken ?? "");
      setHasSent(true);
      setResendState("cooldown");
      setSecondsLeft(RESEND_COOLDOWN_SEC);
      setPhase("confirm");
    } catch {
      // El único fallo posible aquí es un 400 de captcha inválido. Se
      // resetea el widget (tokens de un solo uso) y se permanece en la
      // fase 1.
      setCaptchaToken(TURNSTILE_SITE_KEY ? null : "");
      setCaptchaResetSignal((n) => n + 1);
      setResendState("idle");
      setRequestError(t("requestError"));
    }
  }

  async function handleConfirm(e: FormEvent) {
    e.preventDefault();
    setConfirmError(null);
    setIsPending(true);
    try {
      await confirmEmailVerification(email, code);
    } catch {
      // 400 genérico: código equivocado, caducado, ya usado o intentos
      // agotados son indistinguibles a propósito. Un solo mensaje.
      setConfirmError(t("errorGeneric"));
      setIsPending(false);
      return;
    }
    // La verificación va a revocar los refresh tokens del usuario en el
    // backend, así que cualquier sesión local (de quien ya estaba logueado
    // y sin verificar) muere igualmente: mejor pedir login limpio que dejar
    // una sesión medio viva.
    useAuthStore.getState().clearSession();
    router.push(
      `/${locale}/login?verified=1&redirect=${encodeURIComponent(destination)}`
    );
  }

  function backToRequest() {
    setPhase("request");
    setCode("");
    setConfirmError(null);
    setCaptchaToken(TURNSTILE_SITE_KEY ? null : "");
  }

  const inputClass =
    "w-full px-3 py-2 rounded-md text-sm font-ui bg-[var(--bg-card)] border border-[var(--border)] text-[var(--text-primary)] focus:outline-none focus:border-[var(--accent)] transition-colors";

  const requestDisabled = resendState === "pending" || resendState === "cooldown";
  const requestLabel =
    resendState === "pending"
      ? t("submittingRequest")
      : resendState === "cooldown"
        ? t("resendIn", { s: secondsLeft })
        : hasSent
          ? t("resendLabel")
          : t("submitRequest");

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
                  htmlFor="verify-email"
                  className="block text-xs text-[var(--text-muted)] font-ui"
                >
                  {t("email")}
                </label>
                <input
                  id="verify-email"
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

              {requestError && (
                <p className="text-xs" style={{ color: "var(--danger)" }}>
                  {requestError}
                </p>
              )}

              <Button
                type="submit"
                variant="primary"
                size="lg"
                className="w-full"
                disabled={requestDisabled || captchaToken === null}
                loading={resendState === "pending"}
              >
                {requestLabel}
              </Button>
            </form>
          ) : (
            <form onSubmit={handleConfirm} className="space-y-4">
              <p className="text-xs text-[var(--text-muted)]">{t("codeSent")}</p>

              <div className="space-y-1.5">
                <label
                  htmlFor="verify-code"
                  className="block text-xs text-[var(--text-muted)] font-ui"
                >
                  {t("codeLabel")}
                </label>
                <input
                  id="verify-code"
                  type="text"
                  required
                  inputMode="numeric"
                  maxLength={6}
                  autoComplete="one-time-code"
                  value={code}
                  onChange={(e) => setCode(e.target.value.replace(/\D/g, "").slice(0, 6))}
                  className={inputClass}
                />
                <p className="text-[10px] leading-relaxed text-[var(--text-muted)]">
                  {t("deliveryHint")}
                </p>
                <p className="text-[10px] leading-relaxed text-[var(--text-muted)]">
                  {t("unsubscribeWarning")}
                </p>
              </div>

              {confirmError && (
                <p className="text-xs" style={{ color: "var(--danger)" }}>
                  {confirmError}
                </p>
              )}

              <Button
                type="submit"
                variant="primary"
                size="lg"
                className="w-full"
                disabled={isPending || code.length !== 6}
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
                  <Link
                    href={`/${locale}/recuperar`}
                    className="font-semibold text-[var(--accent)] hover:underline"
                  >
                    {tLogin("forgotLink")}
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
