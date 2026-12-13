# Besttea

A film recommendation site built on the rankers in `backend/ml`. Each browser has its own **To-watch** and **Watched** lists. Start with popular films and scroll for more. Saving or watching a film marks it in place. Press **Refresh** on Recommendations to build a new feed from your lists and leave out films already on them.

## Run

1. If there is no root `.env`, copy `example.env` to `.env` and set `DB_PASSWORD`.
2. From this directory:

   ```sh
   docker compose up --build -d
   ```

3. Open **http://localhost:5173**. The first run migrates PostgreSQL and imports the catalog before starting the API. To see progress, use `docker compose logs -f migrate seed fastapi`. The API docs are at **http://localhost:8000/docs**.

For an existing installation, use the same Compose command. It adds the feed table without clearing the catalog or either list; no re-import is needed.

The seed needs the supplied, trusted `backend/ml/dataset/films_cleaned.pickle` and `films_preprocessed.pickle`. Only the seed container mounts these files. PostgreSQL stores the catalog, model inputs and lists in the `pgdata` volume. `docker compose down` stops the stack without erasing it.

## Rankers and data

The default, `FILM_RANKER=hyperspherical`, is `AutoEncoderRanker` with the supplied `HypersphericalAutoencoder.pth` weights. Other choices are `vanilla`, `knn`, `weighted` and `bm25`. Change this setting in `.env`, then run `docker compose up -d fastapi`. Press **Refresh** to see results from the new ranker; existing feeds keep their order. Rebuild the backend image after changing ML code or checkpoints.

The first personalized feed prepares the selected ranker's catalog in the API worker. Later refreshes reuse it. Scrolling and reopening Recommendations read the saved order instead of reranking. To import a replacement dataset, run:

```sh
docker compose run --rm seed python -m app.seed
docker compose restart fastapi
```

Profiles use a persistent HttpOnly cookie rather than accounts. Clearing it starts a new profile; lists don't sync across browsers. For HTTPS deployments, set `COOKIE_SECURE=true` and proxy `/api` on the same origin as the site. Poster artwork, when available, is loaded from TMDB; the catalog and list actions don't require a TMDB API key.

See [backend/README.md](backend/README.md) for the schema, API and tests, or [frontend/README.md](frontend/README.md) for frontend development.
