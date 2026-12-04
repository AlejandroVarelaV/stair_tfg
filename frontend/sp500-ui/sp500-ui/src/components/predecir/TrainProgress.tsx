"use client";

import { useTranslations } from "next-intl";
import { Card, ErrorState, Button } from "@/components/common";
import { Loader2 } from "lucide-react";
import type { RetrainStatusResponse } from "@/lib/api/types";

interface Props {
  status: RetrainStatusResponse | null;
  isPending: boolean;
  isError: boolean;
  errorMsg: string | null;
  /** Visible solo mientras el job es cancelable (queued/running). */
  showCancelButton?: boolean;
  /** true tras pulsar cancelar y hasta que el polling vea el estado terminal. */
  cancelPending?: boolean;
  onCancel?: () => void;
}

export function TrainProgress({
  status,
  isPending,
  isError,
  errorMsg,
  showCancelButton,
  cancelPending,
  onCancel,
}: Props) {
  const t = useTranslations("predecir.progress");

  if (isError) {
    return (
      <ErrorState
        title={t("errorTitle")}
        description={errorMsg ?? t("errorDescription")}
      />
    );
  }

  const progressPct =
    status?.progress != null ? status.progress * 100 : null;

  function statusLabel() {
    if (isPending) return t("submitting");
    if (status?.status === "queued") return t("queued");
    return t("running");
  }

  return (
    <Card padding="md">
      <div className="flex items-center gap-3 mb-3">
        <Loader2 size={20} className="animate-spin text-[var(--accent)]" />
        <div className="flex-1">
          <p className="font-display font-semibold text-[var(--text-primary)]">
            {statusLabel()}
          </p>
          {status?.job_id && (
            <p className="text-xs text-[var(--text-muted)]">
              Job {status.job_id.slice(0, 8)}…
            </p>
          )}
        </div>
        {showCancelButton && (
          <Button
            variant="outline"
            size="sm"
            disabled={cancelPending}
            onClick={onCancel}
          >
            {cancelPending ? t("cancelling") : t("cancel")}
          </Button>
        )}
      </div>

      <div
        className="w-full h-2 rounded-full overflow-hidden bg-[var(--border)]"
        role="progressbar"
        aria-valuenow={progressPct ?? undefined}
        aria-valuemin={0}
        aria-valuemax={100}
      >
        <div
          className="h-full transition-all duration-500"
          style={{
            width: progressPct != null ? `${progressPct}%` : "20%",
            background: "var(--accent)",
            opacity: progressPct != null ? 1 : 0.4,
          }}
        />
      </div>

      <p className="text-xs text-[var(--text-muted)] mt-2 font-mono">
        {progressPct != null
          ? `${progressPct.toFixed(0)}%`
          : t("indeterminate")}
      </p>
    </Card>
  );
}

TrainProgress.displayName = "TrainProgress";
