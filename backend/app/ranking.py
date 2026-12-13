"""Serve the offline film rankers from one lazily prepared catalog per API worker."""

import asyncio
from contextlib import aclosing
from dataclasses import dataclass

import numpy as np
from sqlalchemy.ext.asyncio import AsyncSession

from app.catalog import ranking_batches
from ml.rankers.base import PreparedIndex
from ml.rankers.registry import DEFAULT_RANKER, IndexBuilder, catalog_ranker


@dataclass
class _Catalog:
    ids: np.ndarray
    row_by_id: dict[int, int]
    index: PreparedIndex

    def rank(self, seed_ids: list[int], excluded_ids: set[int], limit: int | None) -> list[int]:
        queries = np.array(
            [self.row_by_id[i] for i in dict.fromkeys(seed_ids) if i in self.row_by_id], dtype=np.intp,
        )
        if not len(queries):
            return []

        eligible = np.ones(len(self.ids), dtype=bool)
        eligible[queries] = False
        for film_id in excluded_ids:
            row = self.row_by_id.get(film_id)
            if row is not None:
                eligible[row] = False
        candidates = np.flatnonzero(eligible)
        if not len(candidates):
            return []
        k = len(candidates) if limit is None else min(limit, len(candidates))
        top = self.index.rank_rows(queries, candidates, k)
        return self.ids[top].tolist()


def _build_catalog(id_batches: list[np.ndarray], builder: IndexBuilder) -> _Catalog:
    ids = np.concatenate(id_batches)
    row_by_id = {int(film_id): row for row, film_id in enumerate(ids)}
    if len(row_by_id) != len(ids):
        raise ValueError('Duplicate Film.id in ranking catalog')

    return _Catalog(ids, row_by_id, builder.finish())


class RecommendationEngine:
    """Immutable snapshot for a static seeded catalog. Restart workers after reseeding."""

    def __init__(self, name: str = DEFAULT_RANKER) -> None:
        self.name = name
        self._ranker = catalog_ranker(name)
        self._catalog: _Catalog | None = None
        self._lock = asyncio.Lock()

    async def _prepare(self, session: AsyncSession) -> _Catalog | None:
        id_batches = []
        builder = None
        async with aclosing(ranking_batches(session, self._ranker.view)) as source:
            async for film_ids, batch in source:
                if film_ids.ndim != 1 or film_ids.dtype.kind not in 'iu' or len(film_ids) != len(batch):
                    raise ValueError('Expected one integer Film.id for every ranking row')
                if not len(batch):
                    continue
                if builder is None:
                    builder = await asyncio.to_thread(self._ranker.new_builder)
                await asyncio.to_thread(builder.add_batch, batch)
                id_batches.append(film_ids)
        if builder is None:
            return None  # Do not freeze an empty DB if a worker starts before seeding.
        return await asyncio.to_thread(_build_catalog, id_batches, builder)

    async def rank(
        self, session: AsyncSession, seed_ids: list[int], excluded_ids: set[int], limit: int | None,
    ) -> list[int]:
        """Return ordered internal Film.id values (all eligible rows when limit is None)."""
        if not seed_ids or (limit is not None and limit <= 0):
            return []
        if self._catalog is None:
            async with self._lock:
                if self._catalog is None:
                    # Publish only a fully built index, never a partial/failed load.
                    self._catalog = await self._prepare(session)
        if self._catalog is None:
            return []
        return await asyncio.to_thread(self._catalog.rank, seed_ids, excluded_ids, limit)
