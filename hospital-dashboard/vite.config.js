import { defineConfig } from "vite";
import react from "@vitejs/plugin-react";

export default defineConfig({
  plugins: [react()],
  server: {
    // Requests to /api go to the read-only backend (dashboard_server.py in Glaucoma_FL_Project)
    proxy: { "/api": "http://localhost:8000" },
  },
});
