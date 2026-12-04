"use client";

import { useState, useEffect, useRef } from "react";
import Link from "next/link";
import { useLocale, useTranslations } from "next-intl";
import { useRouter, useSearchParams, usePathname } from "next/navigation";
import { Pipeline } from "@/components/predecir/Pipeline";
import { PredictionResults } from "@/components/predecir/PredictionResults";
import { PredictResults } from "@/components/predecir/PredictResults";
import { TrainProgress } from "@/components/predecir/TrainProgress";
import { ConfirmDialog, ErrorState } from "@/components/common";
import {
  useRetrainMutation,
  useRetrainStatus,
  useCancelRetrain,
  useModelsPerformance,
} from "@/lib/api/hooks";
import { useAuthStatus } from "@/lib/auth/useAuthStatus";
import { useAuthStore } from "@/lib/auth/store";
import { isEmailNotVerified } from "@/lib/auth/api";
import type { RetrainRequest } from "@/lib/api/types";

export interface PipelineState {
  ticker: string;
  granularity: "daily" | "weekly" | "monthly";
  horizon: number;
  modelName: string;
  taskType: "regression" | "classification";
  nSplits: number;
  params: Record<string, unknown>;
  expertMode: boolean;
  /** Snapshot of params when the model was last loaded — used for dirty detection. */
  defaultParams: Record<string, unknown>;
}

const VALID_HORIZONS = [1, 5, 21] as const;

function defaultState(modelName: string): PipelineState {
  return {
    ticker: "SPY",
    granularity: "daily",
    horizon: 1,
    modelName,
    taskType: "regression",
    nSplits: 5,
    params: {},
    expertMode: false,
    defaultParams: {},
  };
}

export default function PredecirPage() {
  const t = useTranslations("predecir");
  const tProgress = useTranslations("predecir.progress");
  const tAuth = useTranslations("auth.gate");
  const locale = useLocale();
  const router = useRouter();
  const pathname = usePathname();
  const search = useSearchParams();
  const authStatus = useAuthStatus();
  const user = useAuthStore((s) => s.user);
  // is_verified sale del store, igual que en /verificar — no se llama a
  // fetchMe() aquí, el 403 de /retrain es la red de seguridad para el caso
  // en que este dato esté obsoleto.
  const isUnverified = authStatus === "authenticated" && user != null && !user.is_verified;

  const loginHref = `/${locale}/login?redirect=${encodeURIComponent(
    `${pathname}${search.toString() ? `?${search.toString()}` : ""}`
  )}`;
  const verifyHref = `/${locale}/verificar?redirect=${encodeURIComponent(
    `${pathname}${search.toString() ? `?${search.toString()}` : ""}`
  )}`;

  const initialModel = search.get("model") ?? "ridge";

  const [state, setState] = useState<PipelineState>(() => defaultState(initialModel));

  const [jobId, setJobId] = useState<string | null>(null);
  const [cancelRequested, setCancelRequested] = useState(false);
  const trainProgressRef = useRef<HTMLDivElement>(null);
  const [toggleNuevoEntrenamiento, setToggleNuevoEntrenamiento] =
    useState(false);
  const [showPredictResults, setShowPredictResults] = useState(false);
  const [showResetConfirm, setShowResetConfirm] = useState(false);
  const [showLoginHint, setShowLoginHint] = useState(false);
  const [showVerifyHint, setShowVerifyHint] = useState(false);
  const authHintRef = useRef<HTMLDivElement>(null);
  const [authHintFlash, setAuthHintFlash] = useState(false);
  // Segundo clic con el mismo aviso ya activo (showLoginHint/showVerifyHint
  // no cambian de valor) no re-renderiza por sí solo, así que el efecto de
  // abajo no volvería a correr sin esto — se incrementa en cada pulsación
  // que active un aviso, entra en las deps, y fuerza el efecto aunque los
  // flags se queden igual.
  const [authHintPulse, setAuthHintPulse] = useState(0);

  // dirty: user has edited hyperparams away from the loaded model defaults
  // JSON.stringify is safe here: both objects share the same key order
  // (both initialized from the same spread of meta.default_params).
  const hyperparamsDirty =
    JSON.stringify(state.params) !== JSON.stringify(state.defaultParams);

  const mode: "predict" | "train" =
    toggleNuevoEntrenamiento || hyperparamsDirty ? "train" : "predict";

  // Reset predict results whenever the user changes the model slot. El
  // horizonte queda fuera a propósito: el selector de horizonte del modelo
  // vive también dentro de los resultados, y cambiarlo debe recargar la
  // predicción del otro modelo, no cerrar el panel.
  useEffect(() => {
    setShowPredictResults(false);
  }, [state.ticker, state.granularity, state.modelName]);

  // KPIs for predict mode — same React Query cache key as ModelPiece, no extra network call
  const safeHorizon = (VALID_HORIZONS as readonly number[]).includes(
    state.horizon
  )
    ? (state.horizon as 1 | 5 | 21)
    : undefined;

  const perfData = useModelsPerformance({
    ticker: state.ticker,
    granularity: state.granularity,
    horizon: safeHorizon,
  });
  const perfItem = perfData.data?.models.find(
    (m) => m.model_name === state.modelName
  );

  const retrainMutation = useRetrainMutation();
  const status = useRetrainStatus(jobId);
  const cancelMutation = useCancelRetrain();

  const isDone = status.data?.status === "done";
  const isFailed = status.data?.status === "failed";
  const isCancelled = status.data?.status === "cancelled";
  const isTerminal = isDone || isFailed || isCancelled;
  const isTraining = !!jobId && !isTerminal;
  const canCancel =
    !!jobId &&
    (status.data?.status === "queued" || status.data?.status === "running");

  // Lleva la vista al bloque de progreso cuando un job arranca (jobId pasa
  // a un valor nuevo). Se dispara tras el commit, cuando el ref ya apunta
  // al nodo montado — no en el onClick, donde aún sería null.
  useEffect(() => {
    if (!jobId) return;
    const prefersReducedMotion =
      typeof window !== "undefined" &&
      window.matchMedia("(prefers-reduced-motion: reduce)").matches;
    trainProgressRef.current?.scrollIntoView({
      behavior: prefersReducedMotion ? "auto" : "smooth",
      block: "start",
    });
  }, [jobId]);

  // Los avisos de login/verificación quedan muy por debajo del pliegue (tras
  // el bloque de progreso): sin esto, pulsar "Entrenar" cambia el estado
  // pero el usuario no ve moverse nada y parece que el botón no responde.
  // Mismo patrón que el efecto de arriba (scrollIntoView tras el commit,
  // respeta prefers-reduced-motion) — block:"center" en vez de "start" para
  // que el aviso quede a media pantalla, no pegado al borde.
  useEffect(() => {
    if (!showLoginHint && !showVerifyHint) return;
    const prefersReducedMotion =
      typeof window !== "undefined" &&
      window.matchMedia("(prefers-reduced-motion: reduce)").matches;
    authHintRef.current?.scrollIntoView({
      behavior: prefersReducedMotion ? "auto" : "smooth",
      block: "center",
    });
    // Realce breve para que el ojo lo encuentre nada más llegar. Con
    // reduced-motion no se anima nada: se omite el destello entero en vez
    // de aplicarlo sin transición.
    if (prefersReducedMotion) return;
    setAuthHintFlash(true);
    const id = setTimeout(() => setAuthHintFlash(false), 500);
    return () => clearTimeout(id);
  }, [showLoginHint, showVerifyHint, authHintPulse]);

  function handleCancel() {
    if (!jobId) return;
    cancelMutation.mutate(jobId, {
      onSuccess: () => setCancelRequested(true),
      onError: () => {
        // 404 (no es tuyo/no existe) o 409 (ya terminó): no es un error
        // grave para el usuario, solo refrescamos el estado real del job.
        status.refetch();
      },
    });
  }

  function handleTrain() {
    if (authStatus === "loading") {
      // Aún no se sabe si hay sesión (refresh en vuelo) — no actuar ni
      // mentir con el aviso de login; el usuario puede reintentar en un
      // instante.
      return;
    }
    if (authStatus !== "authenticated") {
      setShowLoginHint(true);
      setAuthHintPulse((n) => n + 1);
      return;
    }
    if (isUnverified) {
      setShowVerifyHint(true);
      setAuthHintPulse((n) => n + 1);
      return;
    }
    setShowLoginHint(false);
    setShowVerifyHint(false);
    const body: RetrainRequest = {
      ticker: state.ticker,
      model_name: state.modelName,
      granularity: state.granularity,
      horizon: state.horizon,
      task_type: state.taskType,
      n_splits: state.nSplits,
      params: state.expertMode ? state.params : {},
    };
    setCancelRequested(false);
    retrainMutation.mutate(body, {
      onSuccess: (resp) => setJobId(resp.job_id),
      onError: (err) => {
        // Red de seguridad para is_verified obsoleto en el store: el 403
        // real del backend manda por encima del gate proactivo de arriba.
        // Cualquier otro error sigue cayendo, sin tocarlo, en el bloque
        // retrainMutation.isError del JSX de abajo.
        if (isEmailNotVerified(err)) {
          router.push(verifyHref);
        }
      },
    });
  }

  function handlePredict() {
    setShowPredictResults(true);
  }

  function handleReset() {
    setState(defaultState("ridge"));
    setJobId(null);
    setCancelRequested(false);
    setToggleNuevoEntrenamiento(false);
    setShowPredictResults(false);
  }

  function confirmReset() {
    handleReset();
    setShowResetConfirm(false);
  }

  return (
    <main className="max-w-screen-2xl mx-auto px-6 lg:px-10 py-10 space-y-12">
      <header className="space-y-2 text-center">
        <h1 className="font-display text-4xl font-bold text-[var(--text-primary)]">
          {t("title")}
        </h1>
        <p className="text-[var(--text-muted)] max-w-2xl mx-auto">
          {mode === "predict" ? t("subtitlePredict") : t("subtitle")}
        </p>
      </header>

      <Pipeline
        state={state}
        onChange={setState}
        onTrain={handleTrain}
        onPredict={handlePredict}
        isTraining={isTraining || retrainMutation.isPending}
        mode={mode}
        toggleNuevoEntrenamiento={toggleNuevoEntrenamiento}
        onToggleNuevoEntrenamiento={setToggleNuevoEntrenamiento}
        hyperparamsDirty={hyperparamsDirty}
        onReset={() => setShowResetConfirm(true)}
      />

      {/* TRAIN mode — existing flow, completely untouched */}
      {mode === "train" && (isTraining || retrainMutation.isPending) && (
        <div ref={trainProgressRef}>
          <TrainProgress
            status={status.data ?? null}
            isPending={retrainMutation.isPending}
            isError={retrainMutation.isError}
            errorMsg={(retrainMutation.error as Error | null)?.message ?? null}
            showCancelButton={canCancel}
            cancelPending={cancelRequested}
            onCancel={handleCancel}
          />
        </div>
      )}

      {mode === "train" && isDone && status.data && (
        <PredictionResults state={state} status={status.data} />
      )}

      {/* TRAIN mode — job cancelado por el usuario (status='cancelled') */}
      {mode === "train" && isCancelled && (
        <div
          className="rounded-lg border px-6 py-8 text-center space-y-2"
          style={{ borderColor: "var(--border)", background: "var(--bg-card)" }}
        >
          <p className="font-display font-semibold text-[var(--text-primary)]">
            {tProgress("cancelledTitle")}
          </p>
          <p className="text-sm text-[var(--text-muted)] max-w-md mx-auto">
            {tProgress("cancelledMsg")}
          </p>
        </div>
      )}

      {/* TRAIN mode — job terminado en 'failed' (fallo real, no cancelación) */}
      {mode === "train" && isFailed && (
        <ErrorState
          title={tProgress("errorTitle")}
          description={status.data?.error ?? tProgress("errorDescription")}
        />
      )}

      {/* TRAIN mode — error al mutar (ej. 503 con training deshabilitado) */}
      {mode === "train" && retrainMutation.isError && !isEmailNotVerified(retrainMutation.error) && !isTraining && !retrainMutation.isPending && (
        <div
          className="rounded-lg border px-6 py-8 text-center space-y-2"
          style={{ borderColor: "var(--border)", background: "var(--bg-card)" }}
        >
          <p className="font-display font-semibold text-[var(--text-primary)]">
            {tProgress("unavailableTitle")}
          </p>
          <p className="text-sm text-[var(--text-muted)] max-w-md mx-auto">
            {tProgress("unavailableMsg")}
          </p>
        </div>
      )}

      <div ref={authHintRef}>
        {/* TRAIN mode — sin sesion: invita a login en vez de disparar la mutacion */}
        {mode === "train" && showLoginHint && authStatus === "anonymous" && (
          <div
            className="rounded-lg border px-6 py-8 text-center space-y-2 transition-colors duration-500"
            style={
              authHintFlash
                ? { borderColor: "var(--accent)", background: "var(--accent-soft)" }
                : { borderColor: "var(--border)", background: "var(--bg-card)" }
            }
          >
            <p className="font-display font-semibold text-[var(--text-primary)]">
              {tAuth("retrainMsg")}
            </p>
            <Link
              href={loginHref}
              className="inline-block text-sm font-semibold text-[var(--accent)] hover:underline"
            >
              {tAuth("loginCta")}
            </Link>
          </div>
        )}

        {/* TRAIN mode — email sin verificar: invita a verificar en vez de disparar la mutacion */}
        {mode === "train" && showVerifyHint && isUnverified && (
          <div
            className="rounded-lg border px-6 py-8 text-center space-y-2 transition-colors duration-500"
            style={
              authHintFlash
                ? { borderColor: "var(--accent)", background: "var(--accent-soft)" }
                : { borderColor: "var(--border)", background: "var(--bg-card)" }
            }
          >
            <p className="font-display font-semibold text-[var(--text-primary)]">
              {tAuth("emailVerificationMsg")}
            </p>
            <Link
              href={verifyHref}
              className="inline-block text-sm font-semibold text-[var(--accent)] hover:underline"
            >
              {tAuth("verifyEmailCta")}
            </Link>
          </div>
        )}
      </div>

      {/* PREDICT mode — instant results from deployed .pkl */}
      {mode === "predict" && showPredictResults && (
        <PredictResults
          state={state}
          perfItem={perfItem}
          onHorizonChange={(horizon) => setState((s) => ({ ...s, horizon }))}
        />
      )}

      {showResetConfirm && (
        <ConfirmDialog
          titleId="predecir-reset-confirm-title"
          title={t("resetConfirmTitle")}
          message={t("resetConfirmMessage")}
          cancelLabel={t("resetConfirmCancel")}
          acceptLabel={t("resetConfirmAccept")}
          onCancel={() => setShowResetConfirm(false)}
          onConfirm={confirmReset}
        />
      )}
    </main>
  );
}
