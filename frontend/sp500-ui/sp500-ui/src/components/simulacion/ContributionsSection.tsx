"use client";

import { useState } from "react";
import { useTranslations } from "next-intl";
import { ChevronDown, ChevronUp, Plus, Trash2 } from "lucide-react";
import { clsx } from "clsx";
import type { ContributionFrequency, ContributionTranche, PeriodicContributions } from "@/lib/api/types";

// ─── Constants ────────────────────────────────────────────────────────────────

const FREQUENCIES: ContributionFrequency[] = [
  "monthly",
  "quarterly",
  "four_monthly",
  "biannual",
  "annual",
  "none",
];

const MAX_TRANCHES = 5;

// ─── Default tranche factory ──────────────────────────────────────────────────

function newTranche(): ContributionTranche {
  return {
    amount:               500,
    frequency:            "monthly",
    start_date:           null,
    start_contribution_n: null,
  };
}

// ─── Component ────────────────────────────────────────────────────────────────

interface Props {
  value: PeriodicContributions | null;
  onChange: (v: PeriodicContributions | null) => void;
}

export function ContributionsSection({ value, onChange }: Props) {
  const t = useTranslations("simulacion.contributions");
  const [open, setOpen] = useState(false);
  const enabled  = value !== null;
  const tranches = value?.tranches ?? [];

  function toggle() {
    if (enabled) {
      onChange(null);
    } else {
      onChange({ tranches: [newTranche()] });
    }
    setOpen(!enabled);
  }

  function addTranche() {
    if (tranches.length >= MAX_TRANCHES) return;
    onChange({ tranches: [...tranches, newTranche()] });
  }

  function removeTranche(idx: number) {
    const next = tranches.filter((_, i) => i !== idx);
    onChange(next.length > 0 ? { tranches: next } : null);
    if (next.length === 0) setOpen(false);
  }

  function patchTranche(idx: number, patch: Partial<ContributionTranche>) {
    const next = tranches.map((tr, i) => (i === idx ? { ...tr, ...patch } : tr));
    onChange({ tranches: next });
  }

  const hasWithdrawal = tranches.some((tr) => tr.amount < 0);

  return (
    <div className="border border-[var(--border)] rounded-md overflow-hidden">
      {/* Header / toggle row */}
      <div className="flex items-center gap-2 px-3 py-2.5 bg-[var(--bg-card)]">
        {/* Enable/disable checkbox */}
        <input
          id="contributions-enabled"
          type="checkbox"
          checked={enabled}
          onChange={toggle}
          className="accent-[var(--accent)] w-4 h-4 cursor-pointer"
        />
        <button
          type="button"
          onClick={() => { if (enabled) setOpen((v) => !v); else toggle(); }}
          className="flex-1 flex items-center justify-between text-xs font-ui font-semibold text-[var(--text-muted)] uppercase tracking-wider hover:text-[var(--text-primary)] transition-colors"
        >
          <label htmlFor="contributions-enabled" className="cursor-pointer">
            {t("title")}
          </label>
          {enabled ? (
            open ? <ChevronUp size={14} /> : <ChevronDown size={14} />
          ) : null}
        </button>
      </div>

      {/* Body: tranche list */}
      {enabled && open && (
        <div className="px-3 pb-4 pt-2 space-y-4 border-t border-[var(--border)]">

          {/* Withdrawal warning */}
          {hasWithdrawal && (
            <div className="flex items-start gap-2 px-3 py-2 rounded-md bg-amber-500/10 border border-amber-500/30 text-amber-400 text-xs font-ui">
              <span className="mt-0.5 shrink-0">⚠</span>
              <span>{t("withdrawalFiscalWarning")}</span>
            </div>
          )}

          {tranches.map((tranche, idx) => (
            <TrancheRow
              key={idx}
              tranche={tranche}
              index={idx}
              total={tranches.length}
              onChange={(patch) => patchTranche(idx, patch)}
              onRemove={() => removeTranche(idx)}
            />
          ))}

          {tranches.length < MAX_TRANCHES ? (
            <button
              type="button"
              onClick={addTranche}
              className="flex items-center gap-1.5 text-xs font-ui text-[var(--accent)] hover:brightness-110 transition-colors"
            >
              <Plus size={12} />
              {t("addTranche")}
            </button>
          ) : (
            <p className="text-xs font-ui text-[var(--text-muted)] italic">
              {t("maxTranchesWarning", { max: MAX_TRANCHES })}
            </p>
          )}
        </div>
      )}
    </div>
  );
}

// ─── TrancheRow ───────────────────────────────────────────────────────────────

interface TrancheRowProps {
  tranche: ContributionTranche;
  index:   number;
  total:   number;
  onChange: (patch: Partial<ContributionTranche>) => void;
  onRemove: () => void;
}

function TrancheRow({ tranche, index, total, onChange, onRemove }: TrancheRowProps) {
  const t = useTranslations("simulacion.contributions");

  const frequencyLabels: Record<ContributionFrequency, string> = {
    monthly:      t("frequencyMonthly"),
    quarterly:    t("frequencyQuarterly"),
    four_monthly: t("frequencyFourMonthly"),
    biannual:     t("frequencyBiannual"),
    annual:       t("frequencyAnnual"),
    none:         t("frequencyNone"),
  };

  const isWithdrawal = tranche.amount < 0;
  // Determine start-condition mode: "date" | "count" | "immediate"
  const [startMode, setStartMode] = useState<"immediate" | "date" | "count">(
    tranche.start_date
      ? "date"
      : tranche.start_contribution_n != null
      ? "count"
      : "immediate"
  );

  function handleStartMode(mode: "immediate" | "date" | "count") {
    setStartMode(mode);
    if (mode === "immediate") {
      onChange({ start_date: null, start_contribution_n: null });
    } else if (mode === "date") {
      onChange({ start_date: tranche.start_date ?? "", start_contribution_n: null });
    } else {
      onChange({ start_date: null, start_contribution_n: tranche.start_contribution_n ?? 1 });
    }
  }

  return (
    <div className="space-y-2 p-3 rounded-md bg-[var(--bg-base)] border border-[var(--border)]">
      {/* Header row: "Tramo N" + remove button */}
      <div className="flex items-center justify-between">
        <span className="text-xs font-ui font-semibold text-[var(--text-muted)] uppercase tracking-wider">
          {t("trancheLabel", { n: index + 1 })}
        </span>
        {total > 1 && (
          <button
            type="button"
            onClick={onRemove}
            className="text-[var(--text-muted)] hover:text-red-400 transition-colors"
            title={t("removeTranche")}
          >
            <Trash2 size={12} />
          </button>
        )}
      </div>

      {/* Amount + Frequency on one row */}
      <div className="grid grid-cols-1 sm:grid-cols-2 gap-2">
        {/* Amount */}
        <div className="space-y-1">
          <label className="block text-xs font-ui text-[var(--text-muted)]">
            {t("amountLabel")}
          </label>
          <input
            type="text"
            inputMode="numeric"
            value={tranche.amount === 0 ? "" : String(tranche.amount)}
            onChange={(e) => {
              const raw = e.target.value.replace(/[^0-9-]/g, "");
              onChange({ amount: raw === "" || raw === "-" ? 0 : parseInt(raw, 10) });
            }}
            placeholder="0"
            className={clsx(
              "w-full px-2 py-1.5 rounded-md text-xs font-mono bg-[var(--bg-card)] border text-[var(--text-primary)] focus:outline-none transition-colors",
              isWithdrawal
                ? "border-red-500/50 focus:border-red-400"
                : "border-[var(--border)] focus:border-[var(--accent)]"
            )}
          />
          {isWithdrawal && (
            <p className="text-[10px] font-ui text-red-400">{t("amountWithdrawalHint")}</p>
          )}
        </div>

        {/* Frequency */}
        <div className="space-y-1">
          <label className="block text-xs font-ui text-[var(--text-muted)]">
            {t("frequencyLabel")}
          </label>
          <select
            value={tranche.frequency}
            onChange={(e) => onChange({ frequency: e.target.value as ContributionFrequency })}
            className="w-full px-2 py-1.5 rounded-md text-xs font-ui bg-[var(--bg-card)] border border-[var(--border)] text-[var(--text-primary)] focus:outline-none focus:border-[var(--accent)] transition-colors"
          >
            {FREQUENCIES.map((f) => (
              <option key={f} value={f}>{frequencyLabels[f]}</option>
            ))}
          </select>
        </div>
      </div>

      {/* Start condition */}
      <div className="space-y-1.5">
        <p className="text-xs font-ui text-[var(--text-muted)]">{t("startConditionLabel")}</p>
        <div className="flex gap-3 flex-wrap">
          {(["immediate", "date", "count"] as const).map((mode) => (
            <label key={mode} className="flex items-center gap-1 cursor-pointer">
              <input
                type="radio"
                name={`start-mode-${index}`}
                value={mode}
                checked={startMode === mode}
                onChange={() => handleStartMode(mode)}
                className="accent-[var(--accent)]"
              />
              <span className="text-xs font-ui text-[var(--text-primary)]">
                {mode === "immediate"
                  ? t("startConditionImmediate")
                  : mode === "date"
                  ? t("startConditionByDate")
                  : t("startConditionByCount")}
              </span>
            </label>
          ))}
        </div>

        {startMode === "date" && (
          <input
            type="date"
            value={tranche.start_date ?? ""}
            onChange={(e) => onChange({ start_date: e.target.value || null })}
            className="w-full px-2 py-1.5 rounded-md text-xs font-ui bg-[var(--bg-card)] border border-[var(--border)] text-[var(--text-primary)] focus:outline-none focus:border-[var(--accent)] transition-colors"
          />
        )}

        {startMode === "count" && (
          <div className="flex items-center gap-2">
            <span className="text-xs font-ui text-[var(--text-muted)]">{t("startCountLabel")}</span>
            <input
              type="number"
              min={1}
              step={1}
              value={tranche.start_contribution_n ?? 1}
              onChange={(e) => onChange({ start_contribution_n: Math.max(1, Number(e.target.value)) })}
              className="w-20 px-2 py-1.5 rounded-md text-xs font-mono bg-[var(--bg-card)] border border-[var(--border)] text-[var(--text-primary)] focus:outline-none focus:border-[var(--accent)] transition-colors"
            />
          </div>
        )}
      </div>
    </div>
  );
}

ContributionsSection.displayName = "ContributionsSection";
