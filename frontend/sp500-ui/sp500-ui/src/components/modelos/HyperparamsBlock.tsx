"use client";

import { useTranslations } from "next-intl";
import { Card } from "@/components/common";

interface Props {
  modelName: string;
  params: Record<string, unknown> | null;
}

function formatValue(v: unknown): string {
  if (v === null) return "null";
  if (v === undefined) return "—";
  if (typeof v === "boolean") return v ? "true" : "false";
  return String(v);
}

export function HyperparamsBlock({ modelName, params }: Props) {
  const t = useTranslations("modelos");
  const tDefs = useTranslations("hyperparamDefs");

  return (
    <Card padding="md">
      <p className="text-xs uppercase tracking-widest text-[var(--text-muted)] mb-3 font-display font-semibold">
        {t("defaultParams")}
      </p>
      {!params || Object.keys(params).length === 0 ? (
        <p className="text-sm text-[var(--text-muted)] italic">{t("noParams")}</p>
      ) : (
        <dl className="space-y-2 text-sm">
          {Object.entries(params).map(([key, value]) => {
            let label: string = key;
            let desc: string | null = null;
            try {
              label = tDefs(`${modelName}.${key}.label`);
            } catch {
              // key not in translations — keep raw key
            }
            try {
              desc = tDefs(`${modelName}.${key}.desc`);
            } catch {
              // no description available
            }
            return (
              <div key={key} className="space-y-0.5">
                <div className="flex justify-between gap-3">
                  <dt className="font-mono text-[var(--text-muted)] truncate" title={key}>
                    {label}
                  </dt>
                  <dd className="font-mono text-[var(--text-primary)] text-right truncate max-w-[55%]">
                    {formatValue(value)}
                  </dd>
                </div>
                {desc && (
                  <p className="text-[10px] text-[var(--text-muted)] italic leading-tight">
                    {desc}
                  </p>
                )}
              </div>
            );
          })}
        </dl>
      )}
    </Card>
  );
}

HyperparamsBlock.displayName = "HyperparamsBlock";
