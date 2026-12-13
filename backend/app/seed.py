"""Import the two trusted catalog snapshots. Run with `python -m app.seed`."""
import argparse
import asyncio
import re
from itertools import batched
from pathlib import Path

import numpy as np
import pandas as pd
from sqlalchemy import String, cast, delete, func, literal, or_, select, tuple_, update
from sqlalchemy.dialects.postgresql import ARRAY, REAL, insert
from sqlalchemy.ext.asyncio import AsyncSession

from app.catalog import CLEANED_COLUMNS, WEIGHTED_NUMERIC
from app.database import async_session_maker
from app.models.films import FEATURE_DIM, Film, FilmFeatures, FilmGenres, Genre

DATASET_DIR = Path(__file__).resolve().parents[1] / 'ml' / 'dataset'
CHUNK_SIZE = 256
FILM_COLUMNS = (
    'title', 'original_title', 'overview', 'original_language', 'popularity',
    'vote_average', 'vote_count', 'release_year', 'runtime', 'poster_path',
)
# df_to_numpy places all numeric columns first, followed by the flattened
# object columns, each group in SOURCE order. Pin that trained layout: a
# reordered/re-sized block can have the same total length but different meaning.
FEATURE_SCALARS = (
    'budget_log1p_norm', 'popularity_log1p_norm', 'release_year_norm',
    'revenue_log1p_norm', 'runtime_log1p_norm', 'vote_average_norm', 'vote_count_log1p_norm',
)
FEATURE_BLOCKS = {
    'genres_multihot': 19, 'keywords_embeddings': 384, 'origin_country_multihot': 21,
    'original_language_onehot': 56, 'original_title_embeddings': 384, 'overview_embeddings': 384,
    'production_companies_embeddings': 384, 'status_onehot': 4, 'tagline_embeddings': 384,
    'title_embeddings': 384,
}
TMDB_ID = re.compile(r'[1-9][0-9]*')


def validate_frames(cleaned: pd.DataFrame, preprocessed: pd.DataFrame) -> None:
    for name, frame in [('cleaned', cleaned), ('preprocessed', preprocessed)]:
        if not isinstance(frame, pd.DataFrame) or frame.empty:
            raise ValueError(f'{name}: expected a nonempty DataFrame')
        keys = frame.index
        if keys.name != 'tmdb_id' or not keys.is_unique or not all(
            isinstance(k, str) and TMDB_ID.fullmatch(k) for k in keys
        ):
            raise ValueError(f'{name}: expected a unique tmdb_id index of canonical decimal strings')

    missing = cleaned.index.difference(preprocessed.index)
    extra = preprocessed.index.difference(cleaned.index)
    if len(missing) or len(extra):
        raise ValueError(f'TMDB key mismatch: {len(missing)} missing and {len(extra)} extra preprocessed keys')
    if tuple(cleaned.columns) != CLEANED_COLUMNS:
        raise ValueError('Unexpected cleaned column names or order')
    for column in ('genres', 'keywords', 'origin_country', 'production_companies'):
        if not all(isinstance(v, list) and all(isinstance(x, str) for x in v) for v in cleaned[column]):
            raise ValueError(f'{column}: expected lists of strings')

    numeric = tuple(preprocessed.select_dtypes(include='number').columns)
    arrays = tuple(preprocessed.select_dtypes(include='object').columns)
    if (numeric != FEATURE_SCALARS or arrays != tuple(FEATURE_BLOCKS)
            or len(preprocessed.columns) != len(numeric) + len(arrays)):
        raise ValueError('Unexpected preprocessed columns, dtypes or feature order')


def feature_matrix(frame: pd.DataFrame) -> np.ndarray:
    """Equivalent to ml.dataset.df_to_numpy on a batch of the validated schema."""
    parts = [frame[list(FEATURE_SCALARS)].to_numpy()]
    for name, width in FEATURE_BLOCKS.items():
        try:
            block = np.stack(frame[name].to_numpy())
        except (TypeError, ValueError) as exc:
            raise ValueError(f'{name}: malformed feature block (expected width {width})') from exc
        if block.shape != (len(frame), width) or block.dtype.kind not in 'biuf':
            raise ValueError(f'{name}: expected {width} numeric values per row')
        parts.append(block)
    matrix = np.concatenate(parts, axis=1, dtype=np.float32)
    if matrix.shape != (len(frame), FEATURE_DIM) or not np.isfinite(matrix).all():
        raise ValueError(f'Expected {FEATURE_DIM} finite float32 features per film')
    return matrix


async def _link_verified_legacy(session: AsyncSession, cleaned: pd.DataFrame) -> None:
    films = Film.__table__
    claimed = films.alias('claimed')
    candidates = await session.execute(select(
        films.c.id, films.c.source_id, films.c.original_title, films.c.release_year,
    ).where(
        films.c.tmdb_id.is_(None), films.c.source_id.is_not(None),
        ~select(claimed.c.id).where(claimed.c.tmdb_id == cast(films.c.source_id, String)).exists(),
    ))
    verified = []
    for film_id, source_id, original_title, release_year in candidates:
        key = str(source_id)
        if (key in cleaned.index and cleaned.at[key, 'original_title'] == original_title
                and cleaned.at[key, 'release_year'] == release_year):
            verified.append(film_id)
    for ids in batched(verified, CHUNK_SIZE):
        await session.execute(update(films).where(films.c.id.in_(ids)).values(
            tmdb_id=cast(films.c.source_id, String),
        ))


def _upsert(table, rows, key, columns):
    stmt = insert(table).values(rows)
    incoming = {c: stmt.excluded[c] for c in columns}
    # An unchanged re-import should not rewrite rows, including large TOASTed vectors.
    return stmt.on_conflict_do_update(
        index_elements=[table.c[key]], set_={**incoming, 'updated_at': func.now()},
        where=or_(*(table.c[c].is_distinct_from(v) for c, v in incoming.items())),
    )


async def _sync_genres(session, film_ids, raw_rows, genres) -> None:
    links = FilmGenres.__table__
    wanted = {(fid, genres[g]) for fid, row in zip(film_ids, raw_rows) for g in row['genres']}
    existing = (await session.execute(select(
        links.c.film_id, links.c.genre_id, links.c.catalog_managed,
    ).where(links.c.film_id.in_(film_ids)))).all()
    obsolete = {(fid, gid) for fid, gid, managed in existing if managed} - wanted
    for pairs in batched(obsolete, CHUNK_SIZE):
        await session.execute(delete(links).where(tuple_(links.c.film_id, links.c.genre_id).in_(pairs)))
    missing = wanted - {(fid, gid) for fid, gid, _ in existing}
    for pairs in batched(missing, CHUNK_SIZE):
        await session.execute(insert(links).values([
            {'film_id': fid, 'genre_id': gid, 'catalog_managed': True} for fid, gid in pairs
        ]).on_conflict_do_nothing())


async def import_catalog(session: AsyncSession, cleaned: pd.DataFrame, preprocessed: pd.DataFrame) -> int:
    """Synchronize one complete snapshot inside the caller's transaction."""
    validate_frames(cleaned, preprocessed)
    await _link_verified_legacy(session, cleaned)
    stale_ids = set(await session.scalars(select(FilmFeatures.film_id)))
    names = sorted({name for names in cleaned['genres'] for name in names})
    for group in batched(names, CHUNK_SIZE):
        await session.execute(insert(Genre.__table__).values([{'name': n} for n in group])
                              .on_conflict_do_nothing(index_elements=['name']))
    genres = dict((await session.execute(select(Genre.name, Genre.id))).all())

    films = Film.__table__
    features = FilmFeatures.__table__
    for start in range(0, len(cleaned), CHUNK_SIZE):
        raw = cleaned.iloc[start:start + CHUNK_SIZE]
        prep = preprocessed.loc[raw.index]  # never assume that the pickles share row order
        matrix = feature_matrix(prep)
        weights = prep[list(WEIGHTED_NUMERIC)].to_numpy(dtype=np.float64).tolist()
        # JSONB cannot represent NaN; retain nulls (e.g. optional poster/runtime)
        # without rounding floats or stringifying lists as a JSON export might.
        rows = raw.astype(object).where(raw.notna(), None).to_dict(orient='records')
        film_rows = [{'tmdb_id': key, **{c: r[c] for c in FILM_COLUMNS}}
                     for key, r in zip(raw.index, rows)]
        await session.execute(_upsert(films, film_rows, 'tmdb_id', FILM_COLUMNS))
        ids_by_key = dict((await session.execute(select(Film.tmdb_id, Film.id).where(
            Film.tmdb_id.in_(raw.index.tolist()),
        ))).all())
        ids = [ids_by_key[key] for key in raw.index]
        await _sync_genres(session, ids, rows, genres)
        # Bind binary float4[] via asyncpg, then cast to the pgvector column
        # type on the server. Avoid text formatting 2411 floats per record.
        feature_rows = [{
            'film_id': fid, 'cleaned': r, 'weighted_numeric': w,
            'features': cast(literal(v.tolist(), type_=ARRAY(REAL)), features.c.features.type),
        } for fid, r, w, v in zip(ids, rows, weights, matrix)]
        await session.execute(_upsert(features, feature_rows, 'film_id', ('cleaned', 'weighted_numeric', 'features')))
        stale_ids.difference_update(ids)

    # Retired films keep their identities, metadata, genres and library links;
    # only membership of the rankable catalog changes.
    for ids in batched(stale_ids, CHUNK_SIZE):
        await session.execute(delete(features).where(features.c.film_id.in_(ids)))
    return len(cleaned)


async def seed_from_files(session: AsyncSession, *, dataset_dir: Path = DATASET_DIR,
                          if_empty: bool = False) -> int | None:
    # Serialize importers, including the readiness check. The lock is released
    # automatically on commit/rollback. Readers see old or new, never half a seed.
    await session.execute(select(func.pg_advisory_xact_lock(0x42455354)))
    if if_empty and (await session.scalar(select(FilmFeatures.film_id).limit(1))) is not None:
        return None
    cleaned = pd.read_pickle(dataset_dir / 'films_cleaned.pickle')
    preprocessed = pd.read_pickle(dataset_dir / 'films_preprocessed.pickle')
    return await import_catalog(session, cleaned, preprocessed)


async def main(if_empty: bool = False) -> None:
    async with async_session_maker.begin() as session:
        count = await seed_from_files(session, if_empty=if_empty)
    if count is None:
        print('Rankable catalog already initialized; skipped import.')
    else:
        print(f'Synchronized {count:,} rankable films.')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--if-empty', action='store_true', help='skip a nonempty catalog without reading pickles')
    asyncio.run(main(if_empty=parser.parse_args().if_empty))
