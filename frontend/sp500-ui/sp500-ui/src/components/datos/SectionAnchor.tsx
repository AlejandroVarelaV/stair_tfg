import { type ReactNode } from "react";

interface Props {
  id: string;
  title: string;
  description?: string;
  children: ReactNode;
}

export function SectionAnchor({ id, title, description, children }: Props) {
  return (
    <section id={id} className="scroll-mt-28 space-y-5">
      <header>
        <p className="font-display text-2xl font-bold text-[var(--text-primary)]">
          {title}
        </p>
        {description && (
          <p className="text-sm text-[var(--text-muted)] mt-1 max-w-2xl">
            {description}
          </p>
        )}
      </header>
      {children}
    </section>
  );
}

SectionAnchor.displayName = "SectionAnchor";
