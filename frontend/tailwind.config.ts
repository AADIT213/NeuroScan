import type { Config } from "tailwindcss";
export default { content: ["./app/**/*.{ts,tsx}", "./components/**/*.{ts,tsx}", "./lib/**/*.{ts,tsx}"], theme: { extend: { colors: { ink: "#08111f", panel: "#101c2d", line: "#22344b", accent: "#49c5e8" } } }, plugins: [] } satisfies Config;
