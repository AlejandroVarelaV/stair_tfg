"use client";

import { useState } from "react";
import { Eye, EyeOff } from "lucide-react";
import { clsx } from "clsx";
import { useTranslations } from "next-intl";

// El botón de mostrar/ocultar vive DENTRO del campo (a la derecha), así que
// hace falta un contenedor relative para posicionarlo sobre el input y un
// padding derecho extra que las tres pantallas no traen en su className
// (todas usan px-3): se añade con clsx sin tocar la cadena que llega de la
// página, para no romper el resto de su estilo.
//
// pr-14 (3.5rem), no pr-10: la raíz de este proyecto es 14px (ver
// globals.css), así que 1rem = 14px aquí, no los 16px que se suele asumir.
// El botón mide ~37px (icono 16px + su propio px-3 de padding), así que
// pr-10 (2.5rem = 35px con esta raíz) deja el borde del content-box DENTRO
// del botón — un solape de 2px medido con getBoundingClientRect, no un
// margen. pr-14 (3.5rem = 49px) dejaba ~12px de hueco real, comprobado.
//
// El estado de visibilidad vive aquí, no en las páginas: cada instancia es
// independiente y arranca siempre oculta (sin persistir entre montajes),
// que es justo lo que se pidió — un simple useState basta.

interface PasswordInputProps {
  id: string;
  value: string;
  onChange: (e: React.ChangeEvent<HTMLInputElement>) => void;
  autoComplete: string;
  required?: boolean;
  minLength?: number;
  maxLength?: number;
  className: string;
}

export function PasswordInput({
  id,
  value,
  onChange,
  autoComplete,
  required,
  minLength,
  maxLength,
  className,
}: PasswordInputProps) {
  const t = useTranslations("auth.passwordVisibility");
  const [visible, setVisible] = useState(false);

  return (
    <div className="relative">
      <input
        id={id}
        type={visible ? "text" : "password"}
        required={required}
        minLength={minLength}
        maxLength={maxLength}
        autoComplete={autoComplete}
        value={value}
        onChange={onChange}
        className={clsx(className, "pr-14")}
      />
      <button
        type="button"
        // Fuera del orden de tabulación a propósito: tras el campo de
        // contraseña se espera llegar al botón de enviar, no a este icono.
        // Sigue siendo accesible por lector de pantalla vía aria-label.
        tabIndex={-1}
        onClick={() => setVisible((v) => !v)}
        aria-label={visible ? t("hide") : t("show")}
        className="absolute inset-y-0 right-0 flex items-center px-3 rounded-sm text-[var(--text-muted)] hover:text-[var(--text-primary)] transition-colors focus-visible:outline focus-visible:outline-2 focus-visible:outline-[var(--accent)]"
      >
        {visible ? <EyeOff size={16} /> : <Eye size={16} />}
      </button>
    </div>
  );
}
