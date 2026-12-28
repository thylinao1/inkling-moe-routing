import tailwindcss from '@tailwindcss/vite'
import react from '@vitejs/plugin-react'
import { defineConfig } from 'vitest/config'

// Relative base so the built app can be served from any static path.
export default defineConfig({
  base: './',
  plugins: [react(), tailwindcss()],
  server: { port: 5183, strictPort: true },
  preview: { port: 4183, strictPort: true },
  test: {
    environment: 'node',
    include: ['src/**/*.test.ts'],
  },
})
