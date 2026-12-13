# Besttea frontend

The React/TypeScript film lists use the live film API. Recommendations (`/`) is the home page; `/to-watch` and `/watched` open the two library lists directly. Save a recommendation, mark it watched, move it between lists, or remove it from the library. On Recommendations, a change marks just that row. Scroll toward the end to load the next page, or use **Load more films**. Only **Refresh** starts a new ranking from your latest lists; switching tabs or reloading the site keeps the same feed order.

## Run locally

With the API running on port 8000:

```sh
npm ci
npm run dev
```

Open the URL Vite prints. To target a different API, set `API_PROXY_TARGET` when starting Vite. All catalog and library requests use same-origin `/api/...`; Vite forwards them without the `/api` prefix. Only the active list is requested. The first response establishes the anonymous profile via an HttpOnly cookie; the client doesn’t manage profile IDs or credentials. Library pages load 20 films at a time. Posters come from TMDB when available and have a local fallback.

- `npm run lint` — check the source with oxlint.
- `npm test` — run API client regression tests (Node 24+, no backend required).
- `npm run build` — type-check and create the production bundle in `dist/`.
- `npm run preview` — preview that bundle locally.

For deployment, serve the SPA entry point for all three page URLs and proxy `/api/*` to the backend (stripping `/api`, preserving cookies). No client environment variables, API keys, or externally hosted fonts are needed.
