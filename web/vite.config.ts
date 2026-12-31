import { defineConfig } from 'vite';

export default defineConfig({
  // Rutas relativas: la página funciona igual en la raíz que dentro de una carpeta.
  base: './',
  build: { target: 'es2023' },
});
