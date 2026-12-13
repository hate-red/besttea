"""Bounded, DB-only inputs for the existing film rankers."""
from collections.abc import AsyncIterator

import numpy as np
import pandas as pd
from pgvector import Vector
from sqlalchemy import LargeBinary, func, select
from sqlalchemy.ext.asyncio import AsyncSession

from app.models.films import FilmFeatures

# JSONB object order is NOT insertion order. BM25 stringifies every column
# name and value; reconstruct the exact source layout (including list order).
CLEANED_COLUMNS = (
    'backdrop_path', 'budget', 'genres', 'imdb_id', 'keywords', 'origin_country',
    'original_language', 'original_title', 'overview', 'popularity', 'poster_path',
    'production_companies', 'revenue', 'runtime', 'status', 'tagline', 'title',
    'vote_average', 'vote_count', 'release_year',
)
WEIGHTED_RAW = ('title', 'overview', 'genres', 'keywords')
WEIGHTED_NUMERIC = (
    'budget_log1p_norm', 'popularity_log1p_norm', 'release_year_norm',
    'revenue_log1p_norm', 'vote_average_norm', 'vote_count_log1p_norm',
)
BATCH_SIZE = 256


async def ranking_batches(
    session: AsyncSession, view: str,
) -> AsyncIterator[tuple[np.ndarray, pd.DataFrame | np.ndarray]]:
    """Stream one snapshot, ordered by internal Film.id; never load ORM Film rows."""
    if view == 'features':
        # Avoid serializing/parsing 79M floats as vector text. Use pgvector's
        # wire format and its matching binary decoder, not a second stored copy.
        fields = [func.vector_send(FilmFeatures.features, type_=LargeBinary)]
    elif view == 'cleaned':
        fields = [FilmFeatures.cleaned]
    elif view == 'weighted':
        fields = [*(FilmFeatures.cleaned[k] for k in WEIGHTED_RAW), FilmFeatures.weighted_numeric]
    else:
        raise ValueError(f'Unknown ranking view: {view!r}')

    stmt = select(FilmFeatures.film_id, *fields).order_by(FilmFeatures.film_id)
    result = await session.stream(stmt.execution_options(yield_per=BATCH_SIZE))
    try:
        async for rows in result.partitions(BATCH_SIZE):
            ids = np.fromiter((r[0] for r in rows), dtype=np.int64, count=len(rows))
            if view == 'features':
                values = np.stack([Vector.from_binary(r[1]).to_numpy() for r in rows])
            elif view == 'cleaned':
                values = pd.DataFrame([r[1] for r in rows], columns=CLEANED_COLUMNS, index=ids)
            else:
                values = pd.DataFrame(
                    [(*r[1:-1], *r[-1]) for r in rows],
                    columns=(*WEIGHTED_RAW, *WEIGHTED_NUMERIC), index=ids,
                )
            yield ids, values
    finally:
        await result.close()
