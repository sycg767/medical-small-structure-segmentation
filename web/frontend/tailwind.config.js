/** @type {import('tailwindcss').Config} */
export default {
  darkMode: "class",
  content: ["./index.html", "./src/**/*.{ts,tsx}"],
  theme: {
    extend: {
      colors: {
        app: "#f3f6fa",
        panel: "#ffffff",
        field: "#f8fafc",
        wash: "#e9eff6",
        rule: "#cbd5e1",
        ink: "#182b43",
        muted: "#475569",
        subtle: "#596b80",
        brand: "#245fa8",
        "brand-hover": "#194b89",
        "brand-soft": "#eaf2fc",
        "brand-line": "#adc7e8",
      },
      fontSize: {
        xs: ["0.8125rem", { lineHeight: "1.25rem" }],
        sm: ["0.9375rem", { lineHeight: "1.5rem" }],
      },
      fontFamily: {
        sans: [
          "Inter",
          "Noto Sans SC",
          "PingFang SC",
          "Microsoft YaHei UI",
          "system-ui",
          "sans-serif",
        ],
        mono: [
          "JetBrains Mono",
          "SF Mono",
          "Cascadia Code",
          "Consolas",
          "monospace",
        ],
      },
    },
  },
  plugins: [],
};
