import { defineConfig } from 'vite'
import react from '@vitejs/plugin-react'

// Dev: `npm run dev` serves the app and forwards API calls to a running
// backend (default: the ragcore-rag-test container). Prod: `npm run build`
// emits dist/, which webapp/server.py serves directly.
const backend = process.env.RAGCORE_BACKEND ?? 'http://localhost:18899'

export default defineConfig({
  plugins: [react()],
  server: {
    proxy: {
      '/api': { target: backend, changeOrigin: true },
    },
  },
  build: {
    outDir: 'dist',
    assetsDir: 'assets',
  },
})
