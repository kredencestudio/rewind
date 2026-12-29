import react from "@vitejs/plugin-react";
import { defineConfig } from "vite";

export default defineConfig(({ mode }) => ({
  plugins: [react()],
  // The demo is opened from a folder it does not know, so its links must be relative.
  base: mode === "demo" ? "./" : "/",
  build: { outDir: mode === "demo" ? "dist-demo" : "dist", copyPublicDir: mode === "demo" },
  server: { proxy: { "/api": "http://localhost:8000" } },
}));
