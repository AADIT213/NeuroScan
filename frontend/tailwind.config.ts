import type { Config } from "tailwindcss";
export default {
  content: ["./app/**/*.{ts,tsx}", "./components/**/*.{ts,tsx}", "./lib/**/*.{ts,tsx}"],
  theme: { extend: { colors: { ink:"#202923", panel:"#fffefa", line:"#dedfd5", accent:"#477b68", canvas:"#f4f3ed", jade:"#477b68" } } },
  plugins: [],
} satisfies Config;
