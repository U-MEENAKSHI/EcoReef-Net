import { defineConfig } from 'vite'
import react from '@vitejs/plugin-react'

// https://vitejs.dev/config/
export default defineConfig({
  plugins: [react()],
  server: {
    proxy: {
      // All /api/* and /flask/* requests are proxied to the Flask backend
      '/api': {
        target: 'http://127.0.0.1:5000',
        changeOrigin: true,
      },
      '/flask': {
        target: 'http://127.0.0.1:5000',
        changeOrigin: true,
      },
    },
  },
})
