import type { Config } from "tailwindcss";

// Palette: cool paper, blue-black ink, stamp-paper indigo, and a highlighter yellow that only ever
// means "this is the passage the answer came from".
const config: Config = {
  content: ["./app/**/*.{ts,tsx}", "./components/**/*.{ts,tsx}"],
  theme: {
    extend: {
      colors: {
        paper: "#F3F5F8",
        panel: "#FFFFFF",
        ink: "#172033",
        muted: "#586274",
        rule: "#D9DEE7",
        indigo: { DEFAULT: "#243B8F", soft: "#E6EAF7", dark: "#1A2B6B" },
        marker: { DEFAULT: "#FFD66B", soft: "#FFF1C7", edge: "#C98F00" },
        court: "#1F7A5C",
        seal: "#B3362B",
      },
      fontFamily: {
        serif: ['"Iowan Old Style"', '"Palatino Linotype"', "Palatino", '"Noto Serif"', '"Noto Serif Devanagari"', '"Noto Serif Kannada"', '"Noto Serif Tamil"', '"Noto Serif Telugu"', "Georgia", "serif"],
        sans: ['"Segoe UI"', '"Helvetica Neue"', '"Noto Sans"', '"Noto Sans Devanagari"', '"Noto Sans Kannada"', '"Noto Sans Tamil"', '"Noto Sans Telugu"', '"Noto Sans Bengali"', '"Noto Sans Gujarati"', '"Noto Sans Malayalam"', '"Noto Sans Gurmukhi"', "system-ui", "sans-serif"],
      },
    },
  },
  plugins: [],
};
export default config;
