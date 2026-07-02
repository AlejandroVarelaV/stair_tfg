"use client";

import { useParams, useSearchParams, useRouter, usePathname, notFound } from "next/navigation";
import { useTranslations, useLocale } from "next-intl";
import Link from "next/link";
import { useMemo } from "react";

import { Card, Button, Skeleton, ErrorState } from "@/components/common";
import { HorizonCard } from "@/components/modelos/HorizonCard";
import { HyperparamsBlock } from "@/components/modelos/HyperparamsBlock";
import { PeriodPerformanceTable } from "@/components/modelos/PeriodPerformanceTable";
import { FeatureImportanceChart } from "@/components/modelos/FeatureImportanceChart";
import { OptimizationPanel } from "@/components/modelos/OptimizationPanel";
import { useModelsList, useModelsPerformance, usePerformanceByPeriod, useFeatureImportance } from "@/lib/api/hooks";
import { aggregateAcrossHorizons } from "@/lib/utils/models-aggregate";
import { ArrowLeft, ArrowRight } from "lucide-react";

const OPTUNA_MODELS = new Set(["xgboost", "xgboost_clf", "random_forest", "random_forest_clf"]);

const KNOWN_FAMILIES = [
  "baseline_mean",
  "ridge",
  "lasso",
  "random_forest",
  "xgboost",
  "lstm",
  "gru",
  "random_forest_clf",
  "xgboost_clf",
  "stacking_clf",
] as const;

type Granularity = "daily" | "weekly" | "monthly";

const GRANULARITIES: { key: Granularity; labelKey: string }[] = [
  { key: "daily",   labelKey: "daily"   },
  { key: "weekly",  labelKey: "weekly"  },
  { key: "monthly", labelKey: "monthly" },
];

const BADGE_STYLE: Record<"regression" | "classification", { bg: string; fg: string }> = {
  regression:     { bg: "rgba(16, 185, 129, 0.15)", fg: "var(--accent)" },
  classification: { bg: "rgba(168, 134, 32, 0.18)", fg: "#c9a227"      },
};

function isGranularity(s: string | null): s is Granularity {
  return s === "daily" || s === "weekly" || s === "monthly";
}

export default function ModelDetailPage() {
  const t        = useTranslations("modelos");
  const tG       = useTranslations("modelos.granularity");
  const tFamilies = useTranslations("modelos.families");
  const tLupa    = useTranslations("lupa.modelos");
  const locale   = useLocale();
  const params   = useParams<{ name: string }>();
  const search   = useSearchParams();
  const router   = useRouter();
  const pathname = usePathname();

  const name = (params.name ?? "").toLowerCase();
  // notFound() throws internally — hooks below are only reached for valid names
  if (!KNOWN_FAMILIES.includes(name as (typeof KNOWN_FAMILIES)[number])) {
    notFound();
  }

  const granularityRaw = search.get("granularity");
  const granularity: Granularity = isGranularity(granularityRaw) ? granularityRaw : "daily";

  function setGranularity(g: Granularity) {
    const next = new URLSearchParams(search.toString());
    next.set("granularity", g);
    router.replace(`${pathname}?${next.toString()}`, { scroll: false });
  }

  const list = useModelsList();
  const h1   = useModelsPerformance({ horizon: 1,  granularity });
  const h5   = useModelsPerformance({ horizon: 5,  granularity });
  const h21  = useModelsPerformance({ horizon: 21, granularity });

  // Highest trained horizon for this model: 21 → 5 → 1.
  // Computed before byPeriodQuery (hooks must stay in fixed order).
  const activeHorizon = useMemo((): 1 | 5 | 21 => {
    if (h21.data?.models.some((m) => m.model_name === name)) return 21;
    if (h5.data?.models.some((m) => m.model_name === name))  return 5;
    return 1;
  }, [h21.data, h5.data, name]);

  const byPeriodQuery = usePerformanceByPeriod({ granularity, horizon: activeHorizon });
  const shapQuery     = useFeatureImportance({ modelName: name });

  const isLoading = list.isLoading || h1.isLoading || h5.isLoading || h21.isLoading;
  const isError   = list.isError   || h1.isError   || h5.isError   || h21.isError;

  const meta = list.data?.models.find((m) => m.name === name) ?? null;

  const aggregated = useMemo(
    () =>
      aggregateAcrossHorizons(
        h1.data?.models  ?? [],
        h5.data?.models  ?? [],
        h21.data?.models ?? []
      ),
    [h1.data, h5.data, h21.data]
  );

  const myAggregate = aggregated.find((a) => a.model_name === name);
  const taskType = (meta?.task_type ?? myAggregate?.task_type ?? "regression") as
    | "regression"
    | "classification";

  const bAndHSharpes = useMemo(() => ({
    h1:  h1.data?.models.find((m) => m.model_name === "baseline_mean")?.oos_metrics.sharpe_ratio_oos  ?? null,
    h5:  h5.data?.models.find((m) => m.model_name === "baseline_mean")?.oos_metrics.sharpe_ratio_oos  ?? null,
    h21: h21.data?.models.find((m) => m.model_name === "baseline_mean")?.oos_metrics.sharpe_ratio_oos ?? null,
  }), [h1.data, h5.data, h21.data]);
  const badge = BADGE_STYLE[taskType];

  return (
    <main className="max-w-screen-2xl mx-auto px-6 lg:px-10 py-10 space-y-12">
      {/* Breadcrumb — propaga granularidad al volver */}
      <nav className="flex items-center text-sm">
        <Link
          href={`/${locale}/modelos?granularity=${granularity}`}
          className="inline-flex items-center gap-2 text-[var(--text-muted)] hover:text-[var(--accent)] transition-colors focus-visible:outline focus-visible:outline-2 focus-visible:outline-[var(--accent)] rounded-sm"
        >
          <ArrowLeft size={16} />
          <span>{t("backToModels")}</span>
        </Link>
      </nav>

      {/* Header con badge task_type */}
      <header className="space-y-2">
        <div className="flex items-center gap-3 flex-wrap">
          <p className="text-xs uppercase tracking-widest text-[var(--text-muted)] font-display font-semibold">
            {t("modelLabel")}
          </p>
          <span
            className="text-[10px] uppercase tracking-widest font-display font-bold px-2 py-0.5 rounded"
            style={{ background: badge.bg, color: badge.fg }}
          >
            {t(`taskBadge.${taskType}`)}
          </span>
        </div>
        <h1 className="font-display text-4xl font-bold text-[var(--text-primary)]">
          {tFamilies(name)}
        </h1>
        <p className="text-[var(--text-muted)] max-w-2xl">
          {tLupa(`description.${name}`)}
        </p>
      </header>

      {/* Selector de granularidad */}
      <div className="flex flex-col gap-1 sm:flex-row sm:items-center sm:gap-3">
        <span className="text-[11px] uppercase tracking-widest text-[var(--text-muted)] font-display font-semibold">
          {t("granularityLabel")}
        </span>
        <div
          role="group"
          aria-label={t("granularityLabel")}
          className="inline-flex rounded-md overflow-hidden border border-[var(--border)]"
        >
          {GRANULARITIES.map((g) => {
            const active = granularity === g.key;
            return (
              <button
                key={g.key}
                onClick={() => setGranularity(g.key)}
                aria-pressed={active}
                className={`px-4 py-1.5 text-xs font-display font-semibold transition-colors ${
                  active
                    ? "bg-[var(--accent)] text-[#080c10]"
                    : "text-[var(--text-primary)] opacity-70 hover:opacity-100 hover:bg-[var(--bg-card-hover)]"
                }`}
              >
                {tG(g.labelKey)}
              </button>
            );
          })}
        </div>
      </div>

      {isError && (
        <ErrorState
          title={t("error.title")}
          description={t("error.description")}
          onRetry={() => {
            list.refetch();
            h1.refetch();
            h5.refetch();
            h21.refetch();
          }}
        />
      )}

      {isLoading && (
        <div className="grid gap-6 md:grid-cols-3">
          {Array.from({ length: 3 }).map((_, i) => (
            <Skeleton key={i} variant="rect" height={280} />
          ))}
        </div>
      )}

      {!isLoading && !isError && (
        <>
          {/* 3 horizontes */}
          <section className="space-y-4">
            <h2 className="font-display text-2xl font-bold text-[var(--text-primary)]">
              {t("performanceTitle")}
            </h2>
            <p className="text-sm text-[var(--text-muted)] max-w-2xl">
              {t("performanceDescription")}
            </p>
            <div className="grid gap-6 md:grid-cols-3">
              {([1, 5, 21] as const).map((h) => (
                <HorizonCard
                  key={h}
                  horizon={h}
                  item={myAggregate?.byHorizon[`h${h}` as "h1" | "h5" | "h21"] ?? null}
                  bAndHSharpe={bAndHSharpes[`h${h}` as "h1" | "h5" | "h21"]}
                  modelName={name}
                />
              ))}
            </div>
          </section>

          {/* Optimización Optuna — solo para modelos arbóreos */}
          {OPTUNA_MODELS.has(name) && (
            <section className="space-y-4">
              <h2 className="font-display text-2xl font-bold text-[var(--text-primary)]">
                Optimización Optuna
              </h2>
              <p className="text-sm text-[var(--text-muted)] max-w-2xl">
                Optimiza los hiperparámetros maximizando el Sharpe OOS via búsqueda bayesiana (TPE).
                Los estudios son persistentes — cada sesión acumula trials sobre el mismo estudio.
              </p>
              <OptimizationPanel
                modelName={name}
                granularity={granularity}
                taskType={taskType}
              />
            </section>
          )}

          {/* Performance por períodos */}
          <section className="space-y-4">
            <h2 className="font-display text-2xl font-bold text-[var(--text-primary)]">
              {t("byPeriod.title")}
            </h2>
            <p className="text-sm text-[var(--text-muted)] max-w-2xl">
              {t("byPeriod.description")}
            </p>
            <PeriodPerformanceTable
              periods={byPeriodQuery.data?.models.find((m) => m.model_name === name)?.periods ?? []}
              taskType={taskType}
              isLoading={byPeriodQuery.isLoading}
              isError={byPeriodQuery.isError}
              onRetry={() => byPeriodQuery.refetch()}
            />
          </section>

          {/* Feature Importance */}
          <section className="space-y-4">
            <h2 className="font-display text-2xl font-bold text-[var(--text-primary)]">
              {t("featureImportance.title")}
            </h2>
            <p className="text-sm text-[var(--text-muted)] max-w-2xl">
              {t("featureImportance.description")}
            </p>
            {granularity !== "daily" && (
              <p className="text-xs text-[var(--text-muted)] italic">
                {t("featureImportance.dailyNote")}
              </p>
            )}
            <FeatureImportanceChart
              modelName={name}
              features={shapQuery.data?.features ?? []}
              method={shapQuery.data?.method ?? null}
              isLoading={shapQuery.isLoading}
              isError={shapQuery.isError}
              onRetry={() => shapQuery.refetch()}
            />
          </section>

          {/* Metadata + hyperparams */}
          <section className="space-y-4">
            <h2 className="font-display text-2xl font-bold text-[var(--text-primary)]">
              {t("metadataTitle")}
            </h2>
            <div className="grid gap-6 md:grid-cols-2">
              <Card padding="md">
                <p className="text-xs uppercase tracking-widest text-[var(--text-muted)] mb-3 font-display font-semibold">
                  {t("technicalInfo")}
                </p>
                <dl className="space-y-2 text-sm">
                  <div className="flex justify-between">
                    <dt className="text-[var(--text-muted)]">{t("className")}</dt>
                    <dd className="font-mono text-[var(--text-primary)]">{meta?.class_name ?? "—"}</dd>
                  </div>
                  <div className="flex justify-between">
                    <dt className="text-[var(--text-muted)]">{t("taskType")}</dt>
                    <dd className="font-mono text-[var(--text-primary)]">{meta?.task_type ?? "—"}</dd>
                  </div>
                  <div className="flex justify-between">
                    <dt className="text-[var(--text-muted)]">{t("requiresSequences")}</dt>
                    <dd className="font-mono text-[var(--text-primary)]">
                      {meta ? (meta.requires_sequences ? t("yes") : t("no")) : "—"}
                    </dd>
                  </div>
                </dl>
              </Card>

              <HyperparamsBlock modelName={name} params={meta?.default_params ?? null} />
            </div>
          </section>

          <footer className="flex justify-end pt-8 border-t border-[var(--border)]">
            <Link href={`/${locale}/predecir?model=${name}&granularity=${granularity}`}>
              <Button variant="primary" size="lg" rightIcon={<ArrowRight size={18} />}>
                {t("ctaPredict")}
              </Button>
            </Link>
          </footer>
        </>
      )}
    </main>
  );
}
