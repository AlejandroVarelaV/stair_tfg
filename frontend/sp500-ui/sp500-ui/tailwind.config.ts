import type { Config } from "tailwindcss";

const config: Config = {
  content: ["./src/**/*.{ts,tsx}"],
  theme: {
    extend: {
      colors: {
        base:            "var(--bg-base)",
        card:            "var(--bg-card)",
        "card-hover":    "var(--bg-card-hover)",
        accent:          "var(--accent)",
        "accent-soft":   "var(--accent-soft)",
        "accent-strong": "var(--accent-strong)",
        primary:         "var(--text-primary)",
        muted:           "var(--text-muted)",
        border:          "var(--border)",
        info:            "var(--info)",
        success:         "var(--success)",
        danger:          "var(--danger)",
        warn:            "var(--warn)",
      },
      fontFamily: {
        ui:      ["var(--font-ui)", "sans-serif"],
        display: ["var(--font-display)", "serif"],
        mono:    ["var(--font-mono)", "ui-monospace", "monospace"],
      },
      borderRadius: {
        sm: "6px",
        md: "10px",
        lg: "14px",
      },
    },
  },
  plugins: [],
};

export default config;
