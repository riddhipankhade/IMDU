// Frontend runtime configuration.
//
// IMDU_API_BASE: where the backend API lives.
//   ""  (default) → same origin as this page. Use this when the backend serves
//                   the frontend (local development, Docker).
//   "https://your-backend.example.com" → when the frontend is hosted
//                   separately (e.g. Vercel). Generate this file at build time,
//                   e.g.: echo "window.IMDU_API_BASE = \"$IMDU_API_BASE\";" > config.js
//                   and add the frontend's origin to the backend's IMDU_CORS_ORIGINS.
window.IMDU_API_BASE = window.IMDU_API_BASE || "";
