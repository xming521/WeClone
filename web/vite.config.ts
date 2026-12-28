import { defineConfig, searchForWorkspaceRoot } from 'vite';
import react from '@vitejs/plugin-react';

export default defineConfig({
  base: './',
  plugins: [react()],
  build: { outDir: '../weclone/web/dist', emptyOutDir: true },
  server: {
    proxy: { '/api': 'http://127.0.0.1:5175' },
    // The style traits live in the Python package, which reads them too.
    fs: { allow: [searchForWorkspaceRoot(process.cwd()), '../weclone/data/agent/distill_style/traits.json'] },
  },
  preview: { proxy: { '/api': 'http://127.0.0.1:5175' } },
});
