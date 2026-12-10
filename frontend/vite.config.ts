import fs from 'node:fs';
import { fileURLToPath } from 'node:url';
import { defineConfig } from 'vite';
import react from '@vitejs/plugin-react';
import tailwindcss from '@tailwindcss/vite';

const frontendDir = fileURLToPath(new URL('.', import.meta.url));
const realFrontendDir = fs.realpathSync(frontendDir);

export default defineConfig({
  root: realFrontendDir,
  plugins: [react(), tailwindcss()],
  server: {
    port: 5173,
    fs: {
      allow: [frontendDir, realFrontendDir],
    },
    proxy: {
      '/api': {
        target: 'http://127.0.0.1:8000',
        changeOrigin: true,
      },
    },
  },
  test: {
    environment: 'jsdom',
    globals: true,
    setupFiles: ['./src/setupTests.ts'],
  },
});
