"use client";

import { Fragment } from "react";
import { clsx } from "clsx";
import { LupaTooltip } from "@/components/common/LupaTooltip";

export interface ModelPerfInfo {
  sharpeLabel?: string;
  isDegenerate: boolean;
  lowSignal:    boolean;
}

export interface ModelSelectorItem {
  name:  string;
  label: string;
  /** Forces the item into a disabled state with a custom reason (e.g. "clasificación — próximamente"), independent of perf flags. */
  disabledReason?: string;
}

export interface ModelSelectorGroup {
  heading?: string;
  models:   ModelSelectorItem[];
}

/**
 * Un modelo en la lista custom de selección (reemplaza <option>): permite fondo
 * gris + tooltip siempre-visible en degenerados, algo que un <select> nativo no
 * soporta de forma fiable entre navegadores.
 */
function ModelListItem({
  label,
  perf,
  isSelected,
  onSelect,
  degenerateTooltip,
  lowSignalTooltip,
  lowSignalTag,
  disabledReason,
}: {
  label: string;
  perf?: ModelPerfInfo;
  isSelected: boolean;
  onSelect: () => void;
  degenerateTooltip: string;
  lowSignalTooltip: string;
  lowSignalTag: string;
  disabledReason?: string;
}) {
  const isDegenerate = !disabledReason && (perf?.isDegenerate ?? false);
  const lowSignal    = !disabledReason && (perf?.lowSignal ?? false);
  const sharpeLabel  = disabledReason ? undefined : perf?.sharpeLabel;
  const isDisabled   = isDegenerate || !!disabledReason;

  const button = (
    <button
      type="button"
      aria-disabled={isDisabled}
      aria-pressed={isSelected}
      onClick={() => {
        if (!isDisabled) onSelect();
      }}
      className={clsx(
        "w-full flex items-center justify-between gap-2 text-left px-3 py-2 rounded-md text-sm font-ui transition-colors duration-150 border",
        isDisabled
          ? "bg-[var(--bg-card)] text-[var(--text-muted)] border-[var(--border)] opacity-50 cursor-not-allowed"
          : isSelected
            ? "bg-[var(--accent)] text-[var(--bg-base)] border-[var(--accent)] font-semibold"
            : "bg-transparent text-[var(--text-primary)] border-[var(--border)] hover:border-[var(--accent)] hover:text-[var(--accent)]"
      )}
    >
      <span className="flex items-center gap-1.5 min-w-0">
        <span className="truncate">
          {label}
          {disabledReason ? ` (${disabledReason})` : ""}
        </span>
        {lowSignal && !isDegenerate && (
          <span
            className={clsx(
              "shrink-0 px-1.5 py-0.5 rounded text-[9px] font-ui font-semibold uppercase tracking-wide border",
              isSelected
                ? "border-[var(--bg-base)] text-[var(--bg-base)]"
                : "border-[var(--border)] text-[var(--text-muted)] bg-[var(--bg-card-hover)]"
            )}
          >
            {lowSignalTag}
          </span>
        )}
      </span>
      {sharpeLabel && (
        <span className="shrink-0 text-xs font-mono opacity-80">{sharpeLabel}</span>
      )}
    </button>
  );

  if (isDegenerate) {
    return (
      <LupaTooltip explanation={degenerateTooltip} alwaysVisible>
        {button}
      </LupaTooltip>
    );
  }
  if (lowSignal) {
    return <LupaTooltip explanation={lowSignalTooltip}>{button}</LupaTooltip>;
  }
  return button;
}

interface ModelSelectorProps {
  groups: ModelSelectorGroup[];
  perfMap: Map<string, ModelPerfInfo>;
  selected: string;
  onSelect: (name: string) => void;
  degenerateTooltip: string;
  lowSignalTooltip: string;
  lowSignalTag: string;
}

export function ModelSelector({
  groups,
  perfMap,
  selected,
  onSelect,
  degenerateTooltip,
  lowSignalTooltip,
  lowSignalTag,
}: ModelSelectorProps) {
  return (
    <div className="flex flex-col gap-1.5">
      {groups.map((g, i) => (
        <Fragment key={g.heading ?? i}>
          {g.heading && (
            <p
              className={clsx(
                "text-[10px] font-ui font-semibold text-[var(--text-muted)] uppercase tracking-widest",
                i > 0 && "pt-1"
              )}
            >
              {g.heading}
            </p>
          )}
          {g.models.map((m) => (
            <ModelListItem
              key={m.name}
              label={m.label}
              perf={m.disabledReason ? undefined : perfMap.get(m.name)}
              disabledReason={m.disabledReason}
              isSelected={selected === m.name}
              onSelect={() => onSelect(m.name)}
              degenerateTooltip={degenerateTooltip}
              lowSignalTooltip={lowSignalTooltip}
              lowSignalTag={lowSignalTag}
            />
          ))}
        </Fragment>
      ))}
    </div>
  );
}

ModelSelector.displayName = "ModelSelector";
