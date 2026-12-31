import { defineConfig } from 'vitest/config';

export default defineConfig({
  // Rutas relativas: la página funciona igual en la raíz que dentro de una carpeta.
  base: './',
  build: { target: 'es2023' },
  // Los de e2e/ son de Playwright y van contra la web compilada.
  test: { include: ['src/**/*.test.ts'] },
});
