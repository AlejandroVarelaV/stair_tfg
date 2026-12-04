"use client";

import { useEffect, useState, useCallback } from "react";
import { useTranslations } from "next-intl";
import type { BrokerPreset, BrokerPresetsResponse } from "@/lib/api/types";

const API_BASE = process.env.NEXT_PUBLIC_API_URL ?? "http://localhost:8000";
// Mismos límites que BacktestRequest.commission_bps / slippage_bps en el
// backend (api/schemas.py). El formulario los revalida en handleSubmit porque
// usa noValidate.
export const MIN_SLIPPAGE = 0.5;
export const MAX_SLIPPAGE = 50;
export const MIN_COMMISSION = 0;
export const MAX_COMMISSION = 100;

export interface CostParams {
  commissionBps: number;
  slippageBps: number;
  brokerPreset: string | null;
}

interface BrokerCostSelectorProps {
  onChange: (params: CostParams) => void;
  initialParams?: Partial<CostParams>;
  disabled?: boolean;
}

function Tooltip({ text }: { text: string }) {
  const t = useTranslations("simulacion.broker");
  const [show, setShow] = useState(false);
  return (
    <span className="relative inline-block ml-1">
      <button
        type="button"
        className="text-[var(--text-muted)] hover:text-[var(--accent)] text-xs font-mono leading-none"
        onMouseEnter={() => setShow(true)}
        onMouseLeave={() => setShow(false)}
        aria-label={t("infoAriaLabel")}
      >
        (i)
      </button>
      {show && (
        <div className="absolute z-50 bottom-full left-1/2 -translate-x-1/2 mb-2 w-72 p-3 text-xs rounded-md shadow-lg bg-[var(--bg-card)] border border-[var(--border)] text-[var(--text-secondary)]">
          {text}
        </div>
      )}
    </span>
  );
}

// label, notes, url_note y verified_on llegan del API en un solo idioma y se
// muestran tal cual; solo se traduce el texto fijo del componente.
function BrokerTooltip({ preset }: { preset: BrokerPreset }) {
  const t = useTranslations("simulacion.broker");
  const [show, setShow] = useState(false);
  return (
    <span className="relative inline-block ml-1">
      <button
        type="button"
        className="text-[var(--text-muted)] hover:text-[var(--accent)] text-xs"
        onMouseEnter={() => setShow(true)}
        onMouseLeave={() => setShow(false)}
        aria-label={t("brokerDetailsAriaLabel")}
      >
        ⓘ
      </button>
      {show && (
        <div className="absolute z-50 bottom-full left-0 mb-2 w-80 p-3 text-xs rounded-md shadow-lg bg-[var(--bg-card)] border border-[var(--border)] text-[var(--text-secondary)]">
          <p className="font-semibold mb-1">{preset.label}</p>
          <p className="mb-1">{preset.notes}</p>
          <p className="text-[var(--text-muted)]">
            {t("verifiedOn", { date: preset.verified_on })}
          </p>
          {preset.url_note && (
            <p className="text-[var(--text-muted)] mt-1 italic">{preset.url_note}</p>
          )}
          <a
            href={preset.url}
            target="_blank"
            rel="noopener noreferrer"
            className="mt-1 inline-block text-[var(--accent)] underline"
          >
            {t("officialFeesLink")}
          </a>
        </div>
      )}
    </span>
  );
}

export function BrokerCostSelector({
  onChange,
  initialParams,
  disabled = false,
}: BrokerCostSelectorProps) {
  const t = useTranslations("simulacion.broker");
  const [presetsData, setPresetsData] = useState<BrokerPresetsResponse | null>(null);
  const [selectedPreset, setSelectedPreset] = useState<string>("__default__");
  const [commissionBps, setCommissionBps] = useState<number>(
    initialParams?.commissionBps ?? 5.0
  );
  const [slippageBps, setSlippageBps] = useState<number>(
    initialParams?.slippageBps ?? 2.0
  );
  const [slippageError, setSlippageError] = useState<string>("");

  // Fetch presets on mount
  useEffect(() => {
    fetch(`${API_BASE}/api/v1/config/broker_presets`)
      .then((r) => r.json())
      .then((data: BrokerPresetsResponse) => {
        setPresetsData(data);
        // Apply initialParams preset if provided
        if (initialParams?.brokerPreset && data.presets[initialParams.brokerPreset]) {
          const p = data.presets[initialParams.brokerPreset];
          setSelectedPreset(initialParams.brokerPreset);
          setCommissionBps(p.commission_bps);
          setSlippageBps(p.slippage_bps);
        }
      })
      .catch(() => {/* silently ignore — presets are a nice-to-have */});
  }, []); // eslint-disable-line react-hooks/exhaustive-deps

  const totalBps = commissionBps + slippageBps;

  const notifyChange = useCallback(
    (commission: number, slippage: number, preset: string | null) => {
      onChange({
        commissionBps: commission,
        slippageBps:   slippage,
        brokerPreset:  preset === "__default__" || preset === "__custom__" ? null : preset,
      });
    },
    [onChange]
  );

  const handlePresetChange = (presetId: string) => {
    setSelectedPreset(presetId);
    if (presetId === "__default__" && presetsData) {
      setCommissionBps(presetsData.default.commission_bps);
      setSlippageBps(presetsData.default.slippage_bps);
      setSlippageError("");
      notifyChange(presetsData.default.commission_bps, presetsData.default.slippage_bps, null);
    } else if (presetId !== "__custom__" && presetsData?.presets[presetId]) {
      const p = presetsData.presets[presetId];
      setCommissionBps(p.commission_bps);
      setSlippageBps(p.slippage_bps);
      setSlippageError("");
      notifyChange(p.commission_bps, p.slippage_bps, presetId);
    }
    // __custom__: keep current values, just change label
  };

  const handleCommissionChange = (val: string) => {
    const n = parseFloat(val);
    if (!isNaN(n) && n >= MIN_COMMISSION) {
      setCommissionBps(n);
      setSelectedPreset("__custom__");
      notifyChange(n, slippageBps, null);
    }
  };

  const handleSlippageChange = (val: string) => {
    const n = parseFloat(val);
    if (!isNaN(n)) {
      setSlippageBps(n);
      setSelectedPreset("__custom__");
      if (n < MIN_SLIPPAGE) {
        setSlippageError(t("slippageMinError", { min: MIN_SLIPPAGE }));
      } else {
        setSlippageError("");
      }
      // Se notifica también el valor inválido: si no, el formulario se queda
      // con el último válido y envía un slippage distinto del que se ve. El
      // formulario (noValidate) lo rechaza en su handleSubmit.
      notifyChange(commissionBps, n, null);
    }
  };

  const getPresetForDisplay = (presetId: string): BrokerPreset | null => {
    if (!presetsData || presetId === "__default__" || presetId === "__custom__") return null;
    return presetsData.presets[presetId] ?? null;
  };

  return (
    <div className="rounded-md border border-[var(--border)] bg-[var(--bg-card)] p-4 space-y-3">
      <h3 className="text-sm font-semibold text-[var(--text-primary)]">
        {t("title")}
      </h3>

      {/* Broker selector */}
      <div className="flex flex-col gap-1">
        <label className="text-xs text-[var(--text-secondary)]">{t("brokerLabel")}</label>
        <div className="flex items-center gap-2">
          <select
            disabled={disabled}
            value={selectedPreset}
            onChange={(e) => handlePresetChange(e.target.value)}
            className="text-sm rounded border border-[var(--border)] bg-[var(--bg-card)] text-[var(--text-primary)] px-2 py-1 focus:outline-none focus:ring-1 focus:ring-[var(--accent)] disabled:opacity-50"
          >
            <option value="__default__">{t("defaultPreset")}</option>
            {presetsData &&
              Object.entries(presetsData.presets).map(([id, p]) => (
                <option key={id} value={id}>
                  {p.label}
                </option>
              ))}
            <option value="__custom__">{t("customPreset")}</option>
          </select>
          {getPresetForDisplay(selectedPreset) && (
            <BrokerTooltip preset={getPresetForDisplay(selectedPreset)!} />
          )}
        </div>
      </div>

      {/* Commission input */}
      <div className="flex items-center gap-2">
        <label className="text-xs text-[var(--text-secondary)] w-36 shrink-0">
          {t("commissionLabel")}
          <Tooltip text={t("tooltipCommission")} />
        </label>
        <input
          type="number"
          disabled={disabled}
          min={MIN_COMMISSION}
          max={MAX_COMMISSION}
          step={0.5}
          value={commissionBps}
          onChange={(e) => handleCommissionChange(e.target.value)}
          className="w-24 text-sm text-right rounded border border-[var(--border)] bg-[var(--bg)] text-[var(--text-primary)] px-2 py-1 focus:outline-none focus:ring-1 focus:ring-[var(--accent)] disabled:opacity-50"
        />
      </div>

      {/* Slippage input */}
      <div className="flex flex-col gap-1">
        <div className="flex items-center gap-2">
          <label className="text-xs text-[var(--text-secondary)] w-36 shrink-0">
            {t("slippageLabel")}
            <Tooltip text={t("tooltipSlippage", { min: MIN_SLIPPAGE })} />
          </label>
          <input
            type="number"
            disabled={disabled}
            min={MIN_SLIPPAGE}
            max={MAX_SLIPPAGE}
            step={0.5}
            value={slippageBps}
            onChange={(e) => handleSlippageChange(e.target.value)}
            className={`w-24 text-sm text-right rounded border px-2 py-1 focus:outline-none focus:ring-1 focus:ring-[var(--accent)] bg-[var(--bg)] text-[var(--text-primary)] disabled:opacity-50 ${
              slippageError ? "border-red-500" : "border-[var(--border)]"
            }`}
          />
        </div>
        {slippageError && (
          <p className="text-xs text-red-500 ml-[9.5rem]">{slippageError}</p>
        )}
      </div>

      {/* Total all-in */}
      <div className="flex items-center justify-between pt-1 border-t border-[var(--border)]">
        <span className="text-xs text-[var(--text-secondary)]">
          {t("totalLabel")}
          <Tooltip text={t("tooltipTotal")} />
        </span>
        <span className="text-sm font-mono font-semibold text-[var(--accent)]">
          {totalBps.toFixed(2)} bps ({(totalBps / 100).toFixed(3)}%)
        </span>
      </div>

      {/* Costs breakdown (shown after backtest) */}
    </div>
  );
}

/** Small read-only summary shown next to backtest results */
export function CostsBreakdownBadge({
  commissionEur,
  slippageEur,
  totalEur,
  asPct,
}: {
  commissionEur: number;
  slippageEur: number;
  totalEur: number;
  asPct: number;
}) {
  const t = useTranslations("simulacion.broker");
  return (
    <div className="text-xs text-[var(--text-muted)] space-y-0.5">
      <p>
        <span className="font-semibold">{t("badgeTotalLabel")}</span>{" "}
        {t("badgeTotalValue", { total: totalEur.toFixed(2), pct: asPct.toFixed(3) })}
      </p>
      <p>
        {t("badgeBreakdown", { commission: commissionEur.toFixed(2), slippage: slippageEur.toFixed(2) })}
      </p>
    </div>
  );
}
