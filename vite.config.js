import { defineConfig } from "vite";

export default defineConfig({
  root: ".",
  publicDir: "example",
  build: {
    outDir: "dist",
    rollupOptions: {
      input: {
        demo: "demo/index.html",
        validate: "test/validate.html",
      },
    },
  },
  server: {
    open: "/demo/",
  },
});
