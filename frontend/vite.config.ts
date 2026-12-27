import react from '@vitejs/plugin-react'
import { defineConfig, loadEnv } from 'vite'

export default defineConfig(({ mode }) => {
  const env = loadEnv(mode, process.cwd(), 'VITE_')
  const configuredApiUrl = env.VITE_API_URL || 'http://127.0.0.1:8000/api/v1'
  const apiTarget = new URL(
    configuredApiUrl,
    'http://127.0.0.1:8000',
  ).origin

  return {
    plugins: [react()],
    server: {
      proxy: {
        '/api': {
          target: apiTarget,
          changeOrigin: true,
        },
      },
    },
  }
})
