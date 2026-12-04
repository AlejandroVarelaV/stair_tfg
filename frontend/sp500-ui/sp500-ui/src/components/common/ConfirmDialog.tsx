"use client";

import { useEffect, useRef } from "react";
import { Card } from "@/components/common/Card";
import { Button } from "@/components/common/Button";

interface Props {
  titleId: string;
  title: string;
  message: string;
  cancelLabel: string;
  acceptLabel: string;
  onCancel: () => void;
  onConfirm: () => void;
}

export function ConfirmDialog({
  titleId,
  title,
  message,
  cancelLabel,
  acceptLabel,
  onCancel,
  onConfirm,
}: Props) {
  const cancelRef = useRef<HTMLButtonElement>(null);

  useEffect(() => {
    cancelRef.current?.focus();
    function handleKeyDown(e: KeyboardEvent) {
      if (e.key === "Escape") onCancel();
    }
    document.addEventListener("keydown", handleKeyDown);
    return () => document.removeEventListener("keydown", handleKeyDown);
  }, [onCancel]);

  return (
    <div
      className="fixed inset-0 z-50 flex items-center justify-center p-4"
      role="dialog"
      aria-modal="true"
      aria-labelledby={titleId}
      onClick={onCancel}
    >
      <div className="absolute inset-0 bg-black/60" />
      <Card
        padding="md"
        className="relative z-10 w-full max-w-sm space-y-4"
        onClick={(e) => e.stopPropagation()}
      >
        <h3 id={titleId} className="text-base font-bold text-[var(--text-primary)]">
          {title}
        </h3>
        <p className="text-sm text-[var(--text-muted)]">{message}</p>
        <div className="flex justify-end gap-2 pt-1">
          <Button ref={cancelRef} variant="outline" size="sm" onClick={onCancel}>
            {cancelLabel}
          </Button>
          <Button variant="danger" size="sm" onClick={onConfirm}>
            {acceptLabel}
          </Button>
        </div>
      </Card>
    </div>
  );
}

ConfirmDialog.displayName = "ConfirmDialog";
