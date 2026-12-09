import { defineConfig } from 'vite';

export default defineConfig({
  base: './',
  build: {
    target: 'es2022',
    sourcemap: false,
    chunkSizeWarningLimit: 4800,
    rollupOptions: {
      output: {
        manualChunks(id) {
          if (id.includes('node_modules/three/') || id.includes('node_modules\\three\\')) {
            return 'three';
          }
          if (
            id.includes('@dimforge/rapier3d-compat') ||
            id.includes('three-mesh-bvh') ||
            id.includes('navcat')
          ) {
            return 'physics';
          }
          return undefined;
        }
      }
    }
  },
  server: {
    host: '0.0.0.0',
    port: 5173
  },
  optimizeDeps: {
    exclude: ['@dimforge/rapier3d-compat']
  }
});
