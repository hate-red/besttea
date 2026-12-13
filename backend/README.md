# Film API

## Catalog and identity

The serving catalog comes from **`ml/dataset/films_cleaned.pickle` and `films_preprocessed.pickle`**, not the earlier `films_with_embeddings.pickle`. The supplied pair contains 32,914 unique films. The seed joins by the string `tmdb_id` index, not by row position or title. It checks the feature layout against the trained model before committing; only load trusted pickle files.

| Table | Contents |
| --- | --- |
| `films` | Internal primary key, unique current `tmdb_id`, titles, synopsis, language, release year, runtime, popularity, votes and poster path. Legacy source IDs and 128-dimensional embeddings are retained but are not ranker inputs. |
| `genres`, `film_genres` | Named genres and film associations for the public catalog. |
| `film_features` | One row per **current, rankable** film. Contains the cleaned fields for BM25, normalized numeric inputs for the weighted model, and a pgvector `vector(2411)` in the feature order used by `ml.dataset.df_to_numpy`. These values are never sent to the browser. |
| `profiles` | Random UUIDs, issued by the server in a persistent HttpOnly cookie. No login or client-supplied profile selector. |
| `library_entries` | One status (`watched` or `to_watch`) per `(profile_id, film_id)`, plus timestamps. Changing status moves a film instead of duplicating it. |
| `recommendation_feeds` | One current version and ordered list of film IDs per profile. No copies of film metadata or embeddings. |

`python -m app.seed --if-empty` initializes the DB on first start. Without the flag it refreshes the current snapshot in a transaction. The seed retains film primary keys, list entries and manual genre links. Legacy rows are linked only if their old source ID, original title and release year all match the current record. Retired or unverified films remain in the database but are not recommendation candidates. Restart API workers after an import so they reload their prepared catalogs.

## Recommendations

`FILM_RANKER` selects `hyperspherical` (default), `vanilla`, `knn`, `bm25` or `weighted`. The autoencoders use the 2,411-dimensional inputs and 256-dimensional latent space of the checkpoints in `ml/pretrained/`. They encode the catalog once per worker, not once per request. BM25 and TF-IDF likewise fit their text statistics once on the current catalog. Pickles are not opened on the request path.

To add a ranker for an existing input view, register its index builder in `ml/rankers/registry.py`. The API handles catalog loading and film-ID mapping; the ranker scores rows and returns ordered candidate positions.

A profile's first visit creates a feed. Only an explicit refresh replaces it. With no history, films are ordered by popularity, vote count and internal ID. Otherwise the ranker uses the **32 most recently changed** current films as positive examples and excludes **all** films on either list. The order is computed for the whole candidate pool, independently of page size. On later reads, film metadata and library status are loaded for just the requested page. A save or watch updates the row's status without changing that order.

## HTTP

The API paths below have no prefix on port 8000. Vite exposes them under `/api/` on the frontend origin and proxies cookies along with the requests.

| Method | Path | Result |
| --- | --- | --- |
| GET | `/recommendations?limit=20` | First page of the browser's saved feed. Each film also has `library_status` (`watched`, `to_watch` or `null`). |
| GET | `/recommendations?limit=20&cursor=…` | Next page of the same feed. Pass the previous page's `X-Next-Cursor` header as the URL-encoded `cursor`; no header means the end. |
| POST | `/recommendations/refresh?limit=20` | Replace this browser's feed using the latest lists and return its first page, with the same pagination header. |
| GET | `/library?status=to_watch&limit=20&offset=0` | A browser's list, newest changes first. Use `watched` for the other list. |
| PUT | `/library/{film_id}` | JSON `{"status":"watched"}` or `{"status":"to_watch"}`; returns 204. Repeating the same status does not duplicate or reorder the entry. |
| DELETE | `/library/{film_id}` | Removes either status for this browser; returns 204, including if already absent. |
| GET | `/films/{film_id}` | Public metadata; 404 for an unknown film. |

List limits are 1–100. A malformed cursor returns 422; a cursor for a replaced feed or a different browser returns 409. Do not mix pages from different feeds. Profile-specific responses aren't cacheable. API clients must keep the issued cookie between requests.

## Local development

Use Python 3.14 and `uv`. Start PostgreSQL with `docker compose up -d postgres` from the root, and set `DB_HOST=127.0.0.1` and the published `DB_PORT` in `.env` for host tools. From `backend/`:

```sh
uv sync --locked
uv run alembic upgrade head
uv run python -m app.seed --if-empty
uv run uvicorn app.main:app --reload
uv run python -m pytest -q
```

To leave an existing training environment untouched, set `UV_PROJECT_ENVIRONMENT=.venv-api` before running the `uv` commands. The `experiments` dependency group adds the plotting/UMAP tools. For the offline comparison, run `uv run python -m ml.run_rankers`.

Two integration checks are opt-in. Set `CATALOG_TEST_DATABASE_URL` to a **disposable** `postgresql+asyncpg://...` database with pgvector available to exercise catalog round trips. Set `BESTTEA_TEST_API` to the URL of a running **test** API seeded with the supplied catalog to exercise feed pagination, refreshes and profile isolation over HTTP. Re-run pytest with either or both variables set.
