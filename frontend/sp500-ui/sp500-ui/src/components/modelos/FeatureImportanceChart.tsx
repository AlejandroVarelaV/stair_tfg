"use client";

import { useTranslations } from "next-intl";
import {
  BarChart,
  Bar,
  XAxis,
  YAxis,
  Tooltip as RechartsTooltip,
  ResponsiveContainer,
  Cell,
} from "recharts";
import { Card, EmptyState, Skeleton, ErrorState } from "@/components/common";
import { supportsExplainability, getExplainabilityMethod } from "@/lib/api/hooks";
import { getFeatureCitation, getMethodCitation } from "@/lib/feature-citations";
import type { ShapFeature } from "@/lib/api/types";

type Method = "shap" | "linear_coefficients" | "permutation_importance" | "no_features";

interface Props {
  modelName: string;
  features: ShapFeature[];
  method: Method | null;
  isLoading: boolean;
  isError: boolean;
  onRetry?: () => void;
}

interface ChartDatum {
  feature_name: string;
  mean_abs_shap: number;
  rank: number;
  n_folds: number;
  citation_short: string;
  description: string;
  display_name: string;
}

export function FeatureImportanceChart({
  modelName,
  features,
  method,
  isLoading,
  isError,
  onRetry,
}: Props) {
  const t         = useTranslations("modelos.featureImportance");
  const tFeat     = useTranslations("datos.featureNames");
  const tFeatLupa = useTranslations("lupa.datos.features");

  // Caso 1: modelo no soportado (unsupported — future models)
  if (!supportsExplainability(modelName) && modelName !== "stacking_clf") {
    return (
      <Card padding="md">
        <EmptyState
          title={t("notSupported.title")}
          description={t("notSupported.description")}
        />
      </Card>
    );
  }

  // Caso 1.5: stacking_clf — EmptyState honesto con cita Wolpert (1992)
  if (modelName === "stacking_clf") {
    const citation = getMethodCitation("stacking_unsupported");
    return (
      <Card padding="md" className="space-y-3">
        <p className="text-xs uppercase tracking-widest text-[var(--text-muted)] font-display font-semibold">
          {t("stacking.title")}
        </p>
        <p className="text-sm text-[var(--text-primary)] leading-relaxed">
          {t("stacking.description")}
        </p>
        <p className="text-[11px] italic text-[var(--text-muted)]">
          Ref: {citation.short}
        </p>
      </Card>
    );
  }

  // Caso 2: error de red o backend
  if (isError) {
    return (
      <ErrorState
        title={t("error.title")}
        description={t("error.description")}
        onRetry={onRetry}
      />
    );
  }

  // Caso 3: cargando
  if (isLoading) {
    return <Skeleton variant="rect" height={420} />;
  }

  // Caso 4: baseline_mean — texto explicativo sin chart
  const expectedMethod = getExplainabilityMethod(modelName);
  if (expectedMethod === "no_features" || method === "no_features") {
    const citation = getMethodCitation("no_features");
    return (
      <Card padding="md" className="space-y-3">
        <p className="text-xs uppercase tracking-widest text-[var(--text-muted)] font-display font-semibold">
          {t("noFeatures.title")}
        </p>
        <p className="text-sm text-[var(--text-primary)] leading-relaxed">
          {t("noFeatures.description")}
        </p>
        <p className="text-[11px] italic text-[var(--text-muted)]">
          Ref: {citation.short}
        </p>
      </Card>
    );
  }

  // Caso 5: Lasso con todos los coef_ ≈ 0
  if (features.length === 0 && method === "linear_coefficients") {
    return (
      <Card padding="md">
        <EmptyState
          title={t("lassoCollapsed.title")}
          description={t("lassoCollapsed.description")}
        />
      </Card>
    );
  }

  // Caso 6: árbol sin datos SHAP aún
  if (features.length === 0) {
    return (
      <Card padding="md">
        <EmptyState title={t("empty.title")} description={t("empty.description")} />
      </Card>
    );
  }

  const top10: ChartDatum[] = features.slice(0, 10).map((f) => {
    const citation = getFeatureCitation(f.feature_name);
    return {
      ...f,
      citation_short: citation.short,
      description:    tryTranslate(tFeatLupa, f.feature_name),
      display_name:   tryTranslate(tFeat, f.feature_name),
    };
  });

  // Recharts layout="vertical" dibuja el primer datum abajo → invertir para rank=1 arriba
  const chartData = [...top10].reverse();

  let subtitleKey: string;
  let noteKey: string;
  switch (method) {
    case "linear_coefficients":
      subtitleKey = "subtitleLinear";
      noteKey     = "noteLinear";
      break;
    case "permutation_importance":
      subtitleKey = "subtitlePermutation";
      noteKey     = "notePermutation";
      break;
    case "shap":
    default:
      subtitleKey = "subtitleShap";
      noteKey     = "noteShap";
  }
  const methodCitation = getMethodCitation(
    (method ?? "shap") as "shap" | "linear_coefficients" | "permutation_importance" | "no_features" | "stacking_unsupported",
    modelName,
  );

  return (
    <Card padding="md">
      <div className="flex items-baseline justify-between mb-4 flex-wrap gap-2">
        <p className="text-xs uppercase tracking-widest text-[var(--text-muted)] font-display font-semibold">
          {t(subtitleKey, { count: top10.length })}
        </p>
        <p className="text-[10px] italic text-[var(--text-muted)]">
          Ref: {methodCitation.short}
        </p>
      </div>

      <div style={{ width: "100%", height: 420, overflow: "visible" }}>
        <ResponsiveContainer>
          <BarChart
            data={chartData}
            layout="vertical"
            margin={{ top: 8, right: 16, left: 8, bottom: 8 }}
          >
            <XAxis
              type="number"
              stroke="var(--text-muted)"
              tick={{ fill: "var(--text-muted)", fontSize: 11 }}
              tickFormatter={(v: number) => v.toFixed(3)}
            />
            <YAxis
              type="category"
              dataKey="display_name"
              stroke="var(--text-muted)"
              tick={{ fill: "var(--text-primary)", fontSize: 12 }}
              width={260}
              interval={0}
            />
            <RechartsTooltip
              cursor={{ fill: "rgba(16, 185, 129, 0.06)" }}
              content={<FeatureTooltip method={method ?? "shap"} />}
            />
            <Bar dataKey="mean_abs_shap" radius={[0, 3, 3, 0]}>
              {chartData.map((d) => (
                <Cell key={d.feature_name} fill="var(--accent)" />
              ))}
            </Bar>
          </BarChart>
        </ResponsiveContainer>
      </div>

      <p className="text-[11px] text-[var(--text-muted)] italic mt-3">
        {t(noteKey)}
      </p>
    </Card>
  );
}

function FeatureTooltip(props: {
  active?: boolean;
  payload?: Array<{ payload: ChartDatum }>;
  method: Method;
}) {
  if (!props.active || !props.payload || props.payload.length === 0) return null;
  const d          = props.payload[0].payload;
  const valueLabel =
    props.method === "linear_coefficients"    ? "Coef. norm."
    : props.method === "permutation_importance" ? "Drop norm."
    : "SHAP";

  return (
    <div
      className="rounded-md border border-[var(--border)] bg-[var(--bg-card)] p-3 shadow-lg max-w-sm"
      style={{ backdropFilter: "blur(8px)" }}
    >
      <p className="font-display font-bold text-sm text-[var(--text-primary)]">
        {d.display_name}
      </p>
      <p className="font-mono text-[10px] text-[var(--text-muted)] mb-2">
        {d.feature_name}
      </p>
      <p className="font-mono text-xs mb-2" style={{ color: "var(--accent)" }}>
        {valueLabel}: {d.mean_abs_shap.toFixed(5)}
      </p>
      <p className="text-xs text-[var(--text-primary)] mb-2 leading-snug">
        {d.description}
      </p>
      <p className="text-[10px] italic text-[var(--text-muted)]">
        Ref: {d.citation_short}
      </p>
    </div>
  );
}

function tryTranslate(t: (key: string) => string, key: string): string {
  try { return t(key); } catch { return key; }
}

FeatureImportanceChart.displayName = "FeatureImportanceChart";
