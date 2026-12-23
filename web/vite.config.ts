import { defineConfig } from 'vite'

const backend = 'http://127.0.0.1:8766'
export default defineConfig({
  build: { outDir: '../dramatist/chat/dist', emptyOutDir: true },
  server: {
    fs: { allow: ['.', '../dramatist/chat/art.js'] },
    proxy: {
      '/models': { target: backend, changeOrigin: true },
      '/chat': { target: backend, changeOrigin: true, headers: { origin: backend } },
    },
  },
})
