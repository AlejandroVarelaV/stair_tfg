"use client";

import { useEffect, useState, useCallback } from "react";
import { useTranslations } from "next-intl";
import type { BrokerPreset, BrokerPresetsResponse } from "@/lib/api/types";

const API_BASE = process.env.NEXT_PUBLIC_API_URL ?? "http://localhost:8000";
const MIN_SLIPPAGE = 0.5;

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

const TOOLTIP_COMMISSION = `Comisión cobrada por el broker por cada operación (compra o venta), expresada en basis points (1 bp = 0.01%). Para presets verificados, el valor proviene de la página oficial del broker.`;
const TOOLTIP_SLIPPAGE   = `Slippage: diferencial entre el precio teórico (cierre) y el precio real de ejecución. No puede ser 0: incluso los market-makers tienen spread bid/ask. Para SPY en horario regular, 1-2 bps es típico. Mínimo permitido: 0.5 bps.`;
const TOOLTIP_TOTAL      = `Total all-in (commission + slippage). Referencia: Trade Republic ~3.5 bps, IBKR ~6 bps, ING ~12 bps, sistema (default) 7 bps. Fuente: López de Prado (2018) cap. 11; Frazzini-Israel-Moskowitz (2015).`;

function Tooltip({ text }: { text: string }) {
  const [show, setShow] = useState(false);
  return (
    <span className="relative inline-block ml-1">
      <button
        type="button"
        className="text-[var(--text-muted)] hover:text-[var(--accent)] text-xs font-mono leading-none"
        onMouseEnter={() => setShow(true)}
        onMouseLeave={() => setShow(false)}
        aria-label="Información"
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

function BrokerTooltip({ preset }: { preset: BrokerPreset }) {
  const [show, setShow] = useState(false);
  return (
    <span className="relative inline-block ml-1">
      <button
        type="button"
        className="text-[var(--text-muted)] hover:text-[var(--accent)] text-xs"
        onMouseEnter={() => setShow(true)}
        onMouseLeave={() => setShow(false)}
        aria-label="Detalles del broker"
      >
        ⓘ
      </button>
      {show && (
        <div className="absolute z-50 bottom-full left-0 mb-2 w-80 p-3 text-xs rounded-md shadow-lg bg-[var(--bg-card)] border border-[var(--border)] text-[var(--text-secondary)]">
          <p className="font-semibold mb-1">{preset.label}</p>
          <p className="mb-1">{preset.notes}</p>
          <p className="text-[var(--text-muted)]">
            Verificado: {preset.verified_on}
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
            Ver comisiones oficiales →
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
      if (slippage < MIN_SLIPPAGE) return; // block invalid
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
    if (!isNaN(n) && n >= 0) {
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
        setSlippageError(`Mínimo: ${MIN_SLIPPAGE} bps. El slippage no puede ser 0 (el spread bid/ask siempre existe).`);
      } else {
        setSlippageError("");
        notifyChange(commissionBps, n, null);
      }
    }
  };

  const getPresetForDisplay = (presetId: string): BrokerPreset | null => {
    if (!presetsData || presetId === "__default__" || presetId === "__custom__") return null;
    return presetsData.presets[presetId] ?? null;
  };

  return (
    <div className="rounded-md border border-[var(--border)] bg-[var(--bg-card)] p-4 space-y-3">
      <h3 className="text-sm font-semibold text-[var(--text-primary)]">
        Costes de transacción
      </h3>

      {/* Broker selector */}
      <div className="flex flex-col gap-1">
        <label className="text-xs text-[var(--text-secondary)]">Broker</label>
        <div className="flex items-center gap-2">
          <select
            disabled={disabled}
            value={selectedPreset}
            onChange={(e) => handlePresetChange(e.target.value)}
            className="text-sm rounded border border-[var(--border)] bg-[var(--bg)] text-[var(--text-primary)] px-2 py-1 focus:outline-none focus:ring-1 focus:ring-[var(--accent)] disabled:opacity-50"
          >
            <option value="__default__">{t("defaultPreset")}</option>
            {presetsData &&
              Object.entries(presetsData.presets).map(([id, p]) => (
                <option key={id} value={id}>
                  {p.label}
                </option>
              ))}
            <option value="__custom__">Custom</option>
          </select>
          {getPresetForDisplay(selectedPreset) && (
            <BrokerTooltip preset={getPresetForDisplay(selectedPreset)!} />
          )}
        </div>
      </div>

      {/* Commission input */}
      <div className="flex items-center gap-2">
        <label className="text-xs text-[var(--text-secondary)] w-36 shrink-0">
          Comisión (bps)
          <Tooltip text={TOOLTIP_COMMISSION} />
        </label>
        <input
          type="number"
          disabled={disabled}
          min={0}
          max={100}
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
            Slippage (bps)
            <Tooltip text={TOOLTIP_SLIPPAGE} />
          </label>
          <input
            type="number"
            disabled={disabled}
            min={MIN_SLIPPAGE}
            max={50}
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
          Total all-in
          <Tooltip text={TOOLTIP_TOTAL} />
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
  return (
    <div className="text-xs text-[var(--text-muted)] space-y-0.5">
      <p>
        <span className="font-semibold">Costes totales:</span>{" "}
        {totalEur.toFixed(2)} € ({asPct.toFixed(3)}% del capital)
      </p>
      <p>Comisión: {commissionEur.toFixed(2)} € · Slippage: {slippageEur.toFixed(2)} €</p>
    </div>
  );
}
