/// <reference types="vite/client" />

import { defineConfig } from "vite";
import react from "@vitejs/plugin-react";

const projectRoot = decodeURIComponent(new URL(".", import.meta.url).pathname)
  .replace(/^\/([A-Za-z]:\/)/, "$1");

export default defineConfig({
  root: projectRoot,
  plugins: [react()],
  server: {
    host: "0.0.0.0",
    port: 5173,
    strictPort: true,
    watch: {
      ignored: [
        "**/node_modules/**",
        "**/.git/**",
        "**/.venv/**",
        "**/AppData/**",
        "**/.vscode/**",
        "**/dist/**",
        "**/build/**",
        "**/.cache/**",
        "**/.vite/**",
        "**/coverage/**",
      ],
    },
  },
});

