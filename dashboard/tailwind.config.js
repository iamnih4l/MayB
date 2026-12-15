/** @type {import('tailwindcss').Config} */
export default {
  darkMode: "class",
  content: ["./index.html", "./src/**/*.{ts,tsx}"],
  theme: {
    extend: {
      fontFamily: {
        sans: ["Inter", "system-ui", "-apple-system", "sans-serif"],
        mono: ["JetBrains Mono", "ui-monospace", "SFMono-Regular", "monospace"],
      },
      colors: {
        slatebg: "#0a0c10",
        panel: "#10141b",
        panelElevated: "#151a23",
        borderSubtle: "#222a36",
      },
      borderRadius: {
        "tremor-default": "0.5rem",
        "tremor-small": "0.375rem",
        "tremor-full": "9999px",
      },
      fontSize: {
        "tremor-label": ["0.75rem", { lineHeight: "1rem" }],
      },
    },
  },
  plugins: [],
};
