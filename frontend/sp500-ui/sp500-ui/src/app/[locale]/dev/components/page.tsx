"use client";

import {
  Button,
  Card,
  Bubble,
  PlayingCard,
  LupaTooltip,
  SectionHeader,
  Skeleton,
  ErrorState,
  EmptyState,
} from "@/components/common";
import { TrendingUp, ArrowRight, Star } from "lucide-react";

function Section({
  title,
  children,
}: {
  title: string;
  children: React.ReactNode;
}) {
  return (
    <section className="space-y-4">
      <h2
        className="text-xs font-semibold tracking-widest uppercase text-[var(--text-muted)]"
        style={{ letterSpacing: "0.12em" }}
      >
        {title}
      </h2>
      {children}
    </section>
  );
}

export default function DevComponentsPage() {
  return (
    <>
      <SectionHeader />

      <div className="max-w-6xl mx-auto px-6 py-10 space-y-14">

        {/* ── Buttons ── */}
        <Section title="Buttons — variants × sizes × states">
          <div className="flex flex-wrap gap-3 items-center">
            <Button variant="primary" size="sm">Primary sm</Button>
            <Button variant="primary" size="md">Primary md</Button>
            <Button variant="primary" size="lg">Primary lg</Button>
            <Button variant="primary" size="md" loading>Loading</Button>
            <Button variant="primary" size="md" leftIcon={<TrendingUp size={15} />}>
              Con icono
            </Button>
          </div>
          <div className="flex flex-wrap gap-3 items-center">
            <Button variant="ghost" size="sm">Ghost sm</Button>
            <Button variant="ghost" size="md">Ghost md</Button>
            <Button variant="ghost" size="md" rightIcon={<ArrowRight size={15} />}>Con icono</Button>
            <Button variant="outline" size="md">Outline</Button>
            <Button variant="danger" size="md">Danger</Button>
            <Button variant="primary" size="md" disabled>Disabled</Button>
          </div>
        </Section>

        {/* ── Cards ── */}
        <Section title="Cards — default y marble">
          <div className="grid grid-cols-1 md:grid-cols-2 gap-4">
            <Card variant="default" padding="md">
              <p className="text-sm text-[var(--text-primary)] font-semibold mb-1">Card default</p>
              <p className="text-xs text-[var(--text-muted)]">Fondo base con borde sutil. Hover a bg-card-hover.</p>
            </Card>
            <Card variant="marble" padding="md">
              <p className="text-sm text-[var(--text-primary)] font-semibold mb-1">Card marble</p>
              <p className="text-xs text-[var(--text-muted)]">Variante premium: borde interior, vignette radial con el acento.</p>
            </Card>
            <Card variant="default" padding="sm">
              <p className="text-xs text-[var(--text-muted)]">Padding sm</p>
            </Card>
            <Card variant="default" padding="lg">
              <p className="text-xs text-[var(--text-muted)]">Padding lg</p>
            </Card>
          </div>
        </Section>

        {/* ── Burbujas sueltas ── */}
        <Section title="Burbujas — sm / md / lg / xl">
          <div className="flex flex-wrap gap-10 items-center">
            <Bubble size="sm">
              <span className="text-sm text-[var(--text-muted)] font-ui">sm</span>
            </Bubble>
            <Bubble size="md">
              <div className="text-center">
                <p className="font-mono text-3xl font-medium text-[var(--accent)]">74%</p>
                <p className="text-sm text-[var(--text-muted)] mt-1">Confianza</p>
              </div>
            </Bubble>
            <Bubble size="lg">
              <div className="text-center">
                <p className="font-mono text-4xl font-medium text-[var(--info)]">+3.7%</p>
                <p className="text-sm text-[var(--text-muted)] mt-1">Predicción 21d</p>
              </div>
            </Bubble>
            <Bubble size="xl">
              <div className="text-center">
                <p className="font-mono text-5xl font-medium text-[var(--text-primary)]">527</p>
                <p className="text-[var(--text-muted)] text-sm mt-1">SPY · cierre</p>
              </div>
            </Bubble>
          </div>
        </Section>

        {/* ── Cúmulo de mercado ── */}
        <Section title="Cúmulo de mercado (preview Fase 2)">
          <div className="relative" style={{ width: 640, height: 420 }}>
            {/* Burbuja central grande */}
            <div className="absolute" style={{ top: 40, left: 180 }}>
              <Bubble size="lg">
                <div>
                  <p className="font-ui text-sm text-[var(--text-muted)] uppercase tracking-wider mb-1">
                    S&amp;P 500
                  </p>
                  <p className="font-mono text-5xl font-medium text-[var(--text-primary)]">527.31</p>
                  <p className="font-mono text-lg text-[var(--success)] mt-1">+1.24%</p>
                </div>
              </Bubble>
            </div>
            {/* Satélites */}
            <div className="absolute" style={{ top: 0, left: 20 }}>
              <Bubble size="sm">
                <div>
                  <p className="text-sm text-[var(--text-muted)]">Sentimiento</p>
                  <p className="font-mono text-2xl text-[var(--accent)] mt-1">Positivo</p>
                </div>
              </Bubble>
            </div>
            <div className="absolute" style={{ top: 200, left: 0 }}>
              <Bubble size="sm">
                <div>
                  <p className="text-sm text-[var(--text-muted)]">Retorno 30d</p>
                  <p className="font-mono text-2xl text-[var(--success)] mt-1">+3.7%</p>
                </div>
              </Bubble>
            </div>
            <div className="absolute" style={{ top: 60, right: 0 }}>
              <Bubble size="sm">
                <div>
                  <p className="text-sm text-[var(--text-muted)]">Mejor modelo</p>
                  <p className="font-mono text-xl text-[var(--info)] mt-1">XGB h21</p>
                </div>
              </Bubble>
            </div>
            <div className="absolute" style={{ top: 240, right: 40 }}>
              <Bubble size="sm">
                <div>
                  <p className="text-sm text-[var(--text-muted)]">Volatilidad</p>
                  <p className="font-mono text-2xl text-[var(--warn)] mt-1">14.2</p>
                </div>
              </Bubble>
            </div>
          </div>
        </Section>

        {/* ── Playing Cards ── */}
        <Section title="PlayingCard — anverso (naipe vintage) y reverso">
          <div className="flex flex-wrap gap-6">
            <PlayingCard
              header={
                <div className="flex items-center justify-between">
                  <span className="font-display text-xs font-semibold uppercase tracking-wider" style={{ color: "var(--card-ink)" }}>
                    LSTM v2
                  </span>
                  <Star size={13} style={{ color: "var(--card-ink)" }} />
                </div>
              }
              body={
                <div className="space-y-3 pt-2">
                  {[
                    { label: "RMSE", val: "12.34", color: "#0c6cb8" },
                    { label: "MAE",  val: "9.81",  color: "#0c8054" },
                    { label: "MAPE", val: "1.8%",  color: "#a46a00" },
                  ].map(({ label, val, color }) => (
                    <div key={label} className="flex justify-between items-baseline">
                      <span className="text-xs" style={{ color: "#5c5c5c" }}>{label}</span>
                      <span className="font-mono text-sm font-medium" style={{ color }}>{val}</span>
                    </div>
                  ))}
                </div>
              }
              footer={
                <button
                  className="w-full text-center text-xs font-display font-semibold py-1"
                  style={{ color: "var(--card-ink)" }}
                >
                  Ver modelo →
                </button>
              }
            />
            <PlayingCard showBack />
          </div>
        </Section>

        {/* ── LupaTooltip ── */}
        <Section title="LupaTooltip — activa la lupa para ver la explicación al hover">
          <div className="flex items-center gap-4">
            <LupaTooltip explanation="RMSE (Root Mean Square Error): mide el error promedio de las predicciones. Cuanto menor, mejor. Un RMSE de 12.34 significa que el modelo se equivoca de media unos 12 puntos en el precio del SPY.">
              <Card padding="sm" className="cursor-help inline-block">
                <span className="font-mono text-lg font-medium text-[var(--info)]">
                  RMSE: 12.34
                </span>
              </Card>
            </LupaTooltip>
            <p className="text-xs text-[var(--text-muted)] max-w-xs">
              Con la lupa activa (toggle arriba a la derecha), pasa el cursor sobre la métrica para ver la explicación.
            </p>
          </div>
        </Section>

        {/* ── Skeleton ── */}
        <Section title="Skeleton — text / circle / rect">
          <div className="space-y-3 max-w-sm">
            <Skeleton variant="text" width="70%" />
            <Skeleton variant="text" width="50%" />
            <div className="flex gap-3 items-center">
              <Skeleton variant="circle" width={40} height={40} />
              <div className="flex-1 space-y-2">
                <Skeleton variant="text" width="60%" />
                <Skeleton variant="text" width="40%" />
              </div>
            </div>
            <Skeleton variant="rect" height={120} />
          </div>
        </Section>

        {/* ── ErrorState / EmptyState ── */}
        <Section title="ErrorState y EmptyState (con mascota Ícaro cuando estén los PNGs)">
          <div className="grid grid-cols-1 md:grid-cols-2 gap-4">
            <Card padding="none">
              <ErrorState
                title="Error al cargar datos"
                description="No se ha podido conectar con la API. Verifica que el backend está en marcha."
                onRetry={() => alert("Reintentando...")}
              />
            </Card>
            <Card padding="none">
              <EmptyState
                title="Sin resultados"
                description="No hay modelos entrenados para este horizonte temporal."
              >
                <Button variant="outline" size="sm">Entrenar modelo</Button>
              </EmptyState>
            </Card>
          </div>
        </Section>

        {/* ── Footer ── */}
        <div
          className="border border-[var(--accent-soft)] rounded-md p-4 text-center text-sm text-[var(--text-muted)]"
          style={{ background: "var(--accent-soft)" }}
        >
          Si estás viendo esto, los cimientos están montados.{" "}
          <strong className="text-[var(--accent)]">StAIr</strong> está listo para construir la landing.
        </div>
      </div>
    </>
  );
}
