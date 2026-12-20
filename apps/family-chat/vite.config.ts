import { defineConfig } from "vite";
import { createRequire } from "node:module";
import { dirname, join } from "node:path";
const vision = dirname(
  createRequire(import.meta.url).resolve("@mediapipe/tasks-vision"),
);
export default defineConfig({
  resolve: {
    alias: {
      "/opendeaf-vision-runtime": join(vision, "wasm"),
      "@opendeaf/pose": join(__dirname, "../../packages/pose/ts/src/index.ts"),
      "@opendeaf/avatar": join(__dirname, "src/avatar/index.ts"),
      "@opendeaf/phrase-match": join(__dirname, "src/phrase-match/index.ts"),
    },
  },
  server: {
    fs: {
      allow: [
        __dirname,
        join(__dirname, "../../packages/pose/ts/src"),
        join(__dirname, "../../packages/safety-lexicon"),
      ],
    },
    proxy: {
      "/api": {
        target: process.env.OPENDEAF_BRIDGE_URL || "http://127.0.0.1:8731",
        changeOrigin: true,
        ws: true,
      },
    },
  },
  build: { target: "es2022" },
});
