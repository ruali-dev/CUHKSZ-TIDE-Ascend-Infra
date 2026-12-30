import { defineConfig } from 'vite';

export default defineConfig({
  // Relative base makes the production build portable to any static sub-path.
  base: './',
  server: {
    host: true,
  },
  build: {
    target: 'es2022',
    chunkSizeWarningLimit: 900,
  },
});
