import { defineConfig, devices } from '@playwright/test';

// Contra la web compilada y solo en Chromium: se prueba la página, no las diferencias entre navegadores.
export default defineConfig({
  testDir: 'e2e',
  fullyParallel: true,
  timeout: 20_000,
  forbidOnly: Boolean(process.env.CI),
  workers: process.env.CI ? 2 : 4,
  reporter: process.env.CI ? 'github' : 'list',
  use: {
    baseURL: 'http://localhost:4180',
    actionTimeout: 5_000,
    trace: 'retain-on-failure',
    // Las pruebas buscan los botones por su nombre en español; las del inglés lo piden ellas.
    locale: 'es-ES',
  },
  projects: [
    {
      name: 'chromium',
      // Sin tarjeta gráfica, WebGL lo dibuja la CPU.
      use: {
        ...devices['Desktop Chrome'],
        launchOptions: { args: ['--enable-unsafe-swiftshader'] },
      },
    },
  ],
  webServer: {
    command: 'npx vite build && npx vite preview --port 4180 --strictPort',
    url: 'http://localhost:4180',
    reuseExistingServer: false,
  },
});
