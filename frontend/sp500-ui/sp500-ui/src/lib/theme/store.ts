"use client";

import { create } from "zustand";
import { persist } from "zustand/middleware";
import { useEffect } from "react";
import type { SavedModelConfig } from "@/lib/api/types";

export type Theme = "dark" | "light";

interface AppState {
  theme: Theme;
  lupaOn: boolean;
  savedModels: SavedModelConfig[];
  setTheme: (t: Theme) => void;
  toggleTheme: () => void;
  setLupa: (v: boolean) => void;
  toggleLupa: () => void;
  addSavedModel: (m: SavedModelConfig) => void;
  removeSavedModel: (id: string) => void;
  clearSavedModels: () => void;
}

export const useAppStore = create<AppState>()(
  persist(
    (set) => ({
      // Valor fijo, no prefers-color-scheme: mismo defecto que ThemeSyncScript.
      theme: "light",
      lupaOn: false,
      savedModels: [],

      setTheme: (t) => set({ theme: t }),
      toggleTheme: () =>
        set((s) => ({ theme: s.theme === "dark" ? "light" : "dark" })),

      setLupa: (v) => set({ lupaOn: v }),
      toggleLupa: () => set((s) => ({ lupaOn: !s.lupaOn })),

      addSavedModel: (m) =>
        set((s) => ({
          savedModels: s.savedModels.some((x) => x.id === m.id)
            ? s.savedModels
            : [...s.savedModels, m],
        })),
      removeSavedModel: (id) =>
        set((s) => ({ savedModels: s.savedModels.filter((m) => m.id !== id) })),
      clearSavedModels: () => set({ savedModels: [] }),
    }),
    { name: "stair-ui-state" }
  )
);

export function useThemeSync() {
  const theme = useAppStore((s) => s.theme);

  useEffect(() => {
    document.documentElement.setAttribute("data-theme", theme);
  }, [theme]);
}
