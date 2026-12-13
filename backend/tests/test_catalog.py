"""Pure importer checks + opt-in PostgreSQL/pgvector round trips (no production DB)."""
import os
import unittest
from pathlib import Path
from unittest.mock import patch
from uuid import UUID, uuid4

import numpy as np
import pandas as pd
from sqlalchemy import func, inspect, select
from sqlalchemy.exc import IntegrityError
from sqlalchemy.ext.asyncio import AsyncSession, create_async_engine

from app.catalog import CLEANED_COLUMNS, WEIGHTED_NUMERIC, WEIGHTED_RAW, ranking_batches
from app.database import Base
from app.models.films import (
    Film,
    FilmFeatures,
    FilmGenres,
    Genre,
    LibraryEntry,
    Profile,
)
from app.seed import (
    FEATURE_BLOCKS,
    FEATURE_SCALARS,
    feature_matrix,
    import_catalog,
    seed_from_files,
    validate_frames,
)


def frames():
    keys = pd.Index(['14', '11', '5'], name='tmdb_id')
    raw, prep = [], []
    for i, key in enumerate(keys, 1):
        raw.append({
            'backdrop_path': '/back.jpg', 'budget': 1_000_000, 'genres': ['Comedy', 'Drama'],
            'imdb_id': f'tt{key}', 'keywords': ['many words', 'é'], 'origin_country': ['US'],
            'original_language': 'en', 'original_title': f'Original {key}', 'overview': f'Overview {i}',
            'popularity': 3.25, 'poster_path': '/poster.jpg', 'production_companies': ['Co.', 'B'],
            'revenue': 2_500_000_000, 'runtime': 90 + i, 'status': 'Released', 'tagline': 'Tagline',
            'title': f'Title {key}', 'vote_average': 8.0, 'vote_count': 99, 'release_year': 2000 + i,
        })
        # Distinguishable scalar and vector slots; weights intentionally not
        # exactly representable in float32. Interleave columns as in the file.
        features = {c: (i + j) / 113 for j, c in enumerate(FEATURE_SCALARS)}
        features.update({c: np.arange(n) + i * 1000 + j for j, (c, n) in enumerate(FEATURE_BLOCKS.items())})
        prep.append(dict(sorted(features.items())))
    return pd.DataFrame(raw, index=keys), pd.DataFrame(prep, index=keys).iloc[::-1]


class CatalogValidationTests(unittest.TestCase):
    def test_feature_layout_is_exactly_the_trained_layout(self):
        from ml.dataset import df_to_numpy

        clean, prep = frames()
        validate_frames(clean, prep)
        matrix = feature_matrix(prep.loc[clean.index])
        self.assertEqual(matrix.dtype, np.float32)
        self.assertEqual(matrix.shape, (3, 2411))
        np.testing.assert_array_equal(matrix, df_to_numpy(prep.loc[clean.index]))

    def test_bad_keys_and_reordered_columns_are_rejected(self):
        c, p = frames()
        for bad in (p.iloc[:-1], pd.concat([p, p.iloc[:1]]), p.rename(index={'5': 5}),
                    p.rename_axis('id'), p.iloc[:, ::-1]):
            with self.subTest(), self.assertRaises(ValueError):
                validate_frames(c, bad)
        with self.assertRaises(ValueError):
            validate_frames(c.drop(columns='backdrop_path'), p)

    def test_bad_blocks_rejected_even_when_total_width_is_unchanged(self):
        _, p = frames()
        p['genres_multihot'] = p['genres_multihot'].map(lambda x: x[:-1])
        p['overview_embeddings'] = p['overview_embeddings'].map(lambda x: np.append(x, 0))
        with self.assertRaisesRegex(ValueError, 'genres_multihot'):
            feature_matrix(p)
        _, p = frames()
        p.at['11', 'release_year_norm'] = np.inf
        with self.assertRaisesRegex(ValueError, 'finite'):
            feature_matrix(p)


TEST_URL = os.getenv('CATALOG_TEST_DATABASE_URL')


@unittest.skipUnless(TEST_URL, 'Set CATALOG_TEST_DATABASE_URL to an explicit disposable asyncpg database')
class CatalogDatabaseTests(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        # Own all fixture DDL and data in a rolled-back, private schema. Do not
        # use settings/.env or assume that public has been seeded/migrated.
        engine = create_async_engine(TEST_URL)
        self.addAsyncCleanup(engine.dispose)
        conn = await engine.connect()
        self.addAsyncCleanup(conn.close)
        tx = await conn.begin()
        self.addAsyncCleanup(tx.rollback)
        await conn.exec_driver_sql('CREATE EXTENSION IF NOT EXISTS vector')
        schema = 'catalog_test_' + uuid4().hex
        await conn.exec_driver_sql(f'CREATE SCHEMA {schema}')
        await conn.exec_driver_sql(f'SET LOCAL search_path TO {schema}, public')
        await conn.run_sync(lambda sync: Base.metadata.create_all(sync, checkfirst=False))
        self.s = AsyncSession(conn, expire_on_commit=False, join_transaction_mode='create_savepoint')
        self.addAsyncCleanup(self.s.close)

    async def test_round_trip_all_views_are_bounded_ordered_and_exact(self):
        from ml.dataset import df_to_numpy

        c, p = frames()
        root = Path('/fixture')
        with patch('app.seed.pd.read_pickle', side_effect=[c, p]) as read:
            self.assertEqual(await seed_from_files(self.s, dataset_dir=root, if_empty=True), len(c))
        self.assertEqual([x.args[0] for x in read.call_args_list], [root / f'films_{n}.pickle' for n in ('cleaned', 'preprocessed')])
        with patch('app.seed.pd.read_pickle', side_effect=AssertionError('unexpected file access')):
            self.assertIsNone(await seed_from_files(self.s, dataset_dir=root, if_empty=True))

        ordered = (await self.s.execute(select(Film.id, Film.tmdb_id).order_by(Film.id))).all()
        film_ids, keys = map(list, zip(*ordered))
        with patch('app.catalog.BATCH_SIZE', 2):
            for view in ('features', 'cleaned', 'weighted'):
                batches = [b async for b in ranking_batches(self.s, view)]
                self.assertEqual([len(ids) for ids, _ in batches], [2, 1])
                np.testing.assert_array_equal(np.concatenate([ids for ids, _ in batches]), film_ids)
                data = [d for _, d in batches]
                if view == 'features':
                    self.assertTrue(all(d.dtype == np.float32 for d in data))
                    np.testing.assert_array_equal(np.concatenate(data), df_to_numpy(p.loc[keys]))
                else:
                    expected = c.loc[keys, list(CLEANED_COLUMNS)] if view == 'cleaned' else (
                        c.loc[keys, list(WEIGHTED_RAW)].join(p[list(WEIGHTED_NUMERIC)])
                    )
                    expected.index = film_ids
                    pd.testing.assert_frame_equal(pd.concat(data), expected, check_exact=True)

    async def test_refresh_preserves_legacy_ids_links_embeddings_and_profiles(self):
        c, p = frames()
        base = {
            'title': 'Legacy', 'original_language': 'en', 'popularity': 1.0, 'vote_average': 8.0,
            'vote_count': 10, 'overview': 'Legacy overview', 'embedding': [1.0] * 128,
        }
        good = Film(source_id=11, original_title=c.at['11', 'original_title'],
                    release_year=int(c.at['11', 'release_year']), **base)
        collision = Film(source_id=14, original_title='Different film', release_year=1988, **base)
        orphan = Film(original_title=c.at['5', 'original_title'], release_year=int(c.at['5', 'release_year']), **base)
        manual = Genre(name='Independent')
        good.genres.append(manual)
        orphan.genres.append(manual)
        profile = Profile()
        self.s.add_all([good, collision, orphan, profile])
        await self.s.flush()
        self.assertIsInstance(profile.id, UUID)

        await import_catalog(self.s, c, p)
        ids = dict((await self.s.execute(select(Film.tmdb_id, Film.id).where(Film.tmdb_id.is_not(None)))).all())
        self.assertEqual(ids['11'], good.id)
        self.assertNotEqual(ids['14'], collision.id)
        self.assertNotEqual(ids['5'], orphan.id)
        self.assertEqual(await self.s.scalar(select(Film.embedding).where(Film.id == good.id)), [1.0] * 128)
        current = await self.s.get(Film, ids['14'])
        self.assertIn('embedding', inspect(current).unloaded)
        self.assertEqual(await self.s.scalar(select(Film.title).where(Film.id == collision.id)), 'Legacy')
        entry = LibraryEntry(profile_id=profile.id, film_id=ids['5'], status='watched')
        self.s.add(entry)
        await self.s.flush()
        self.assertIsNotNone(entry.updated_at.tzinfo)
        with self.assertRaises(IntegrityError):
            async with self.s.begin_nested():
                self.s.add(LibraryEntry(profile_id=profile.id, film_id=good.id, status='invalid'))
                await self.s.flush()

        async def links(fid):
            return set(await self.s.scalars(select(Genre.name).join(FilmGenres).where(FilmGenres.film_id == fid)))

        self.assertEqual(await links(good.id), {'Independent', 'Drama', 'Comedy'})
        c, p = c.drop('5'), p.drop('5')
        c.at['11', 'genres'] = ['Thriller']
        c.at['11', 'title'] = 'Revised title'
        c.at['11', 'poster_path'] = None
        p.at['11', 'budget_log1p_norm'] = 1.0
        for _ in range(2):
            await import_catalog(self.s, c, p)
            self.assertEqual(await links(good.id), {'Independent', 'Thriller'})
            self.assertEqual(await links(orphan.id), {'Independent'})
            self.assertEqual(set(await self.s.scalars(select(FilmFeatures.film_id))), {ids['11'], ids['14']})
            self.assertEqual(await self.s.scalar(select(func.count()).select_from(Film)), 5)
            self.assertEqual(await self.s.scalar(select(LibraryEntry.status).where(LibraryEntry.film_id == ids['5'])), 'watched')
            title, path = (await self.s.execute(select(Film.title, Film.poster_path).where(Film.id == good.id))).one()
            self.assertEqual(title, 'Revised title')
            self.assertIsNone(path)
            self.assertEqual((await self.s.get(FilmFeatures, good.id)).weighted_numeric[0], 1.0)

    async def test_late_validation_failure_rolls_back_first_batch(self):
        c, p = frames()
        p.at['11', 'genres_multihot'] = np.zeros(2)
        with patch('app.seed.CHUNK_SIZE', 1), self.assertRaisesRegex(ValueError, 'genres_multihot'):
            async with self.s.begin():
                await import_catalog(self.s, c, p)
        self.assertEqual(await self.s.scalar(select(func.count()).select_from(Film)), 0)
        self.assertEqual(await self.s.scalar(select(func.count()).select_from(FilmFeatures)), 0)


if __name__ == '__main__':
    unittest.main()
