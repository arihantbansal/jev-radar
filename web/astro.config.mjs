import { defineConfig } from "astro/config";

export default defineConfig({
  // Scene images and traces are read straight from ../assets and ../data, so dev must serve the repo root.
  vite: { server: { fs: { allow: [".."] } } },
});
