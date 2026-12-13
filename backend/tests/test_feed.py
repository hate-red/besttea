"""Feed regressions. PostgreSQL cases use only an explicitly disposable test URL."""
import asyncio
import os
import unittest
from datetime import UTC, datetime, timedelta
from unittest.mock import AsyncMock, Mock, patch
from uuid import UUID, uuid4

import httpx
import numpy as np
from fastapi import FastAPI
from sqlalchemy import func, insert, select
from sqlalchemy.ext.asyncio import async_sessionmaker, create_async_engine

from app import feed, ranking
from app.database import Base, get_session
from app.models.films import FEATURE_DIM, Film, FilmFeatures, LibraryEntry, RecommendationFeed
from app.profiles import PROFILE_COOKIE
from app.routers.films import router

NEXT = 'X-Next-Cursor'
FEED = '/recommendations'
REFRESH = '/recommendations/refresh'
TEST_URL = os.getenv('CATALOG_TEST_DATABASE_URL')


def ids(response):
    response.raise_for_status()
    return [film['id'] for film in response.json()]


class FeedUnitTests(unittest.IsolatedAsyncioTestCase):
    def test_cursor_round_trip_and_invalid_encodings(self):
        cursor = feed._Cursor(uuid4(), 1245)
        token = cursor.encode()
        self.assertEqual(feed._Cursor.decode(token), cursor)
        for invalid in ('', '!' * len(token), 'é' * len(token), token[:-1], token + '=',
                        feed._Cursor(cursor.version, 0).encode(), feed._Cursor(cursor.version, 2**32 - 1).encode()):
            with self.subTest(token=invalid), self.assertRaises(feed.InvalidCursor):
                feed._Cursor.decode(invalid)

    async def test_full_personalized_rank_returns_every_eligible_id(self):
        async def batches(session, view):
            self.assertEqual(view, 'features')
            yield np.array([4, 17, 81, 92, 111]), np.array([[1, 0], [1, 0], [-1, 0], [1, 1], [1, 0]], dtype=np.float32)

        with patch.object(ranking, 'ranking_batches', batches):
            engine = ranking.RecommendationEngine('knn')
            self.assertEqual(await engine.rank(None, [4], {4, 17}, limit=None), [111, 92, 81])


@unittest.skipUnless(TEST_URL, 'Set CATALOG_TEST_DATABASE_URL to an explicit disposable asyncpg database')
class FeedDatabaseTests(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        # Private schema, real request transactions on separate connections:
        # a single rolled-back transaction cannot exercise worker races.
        schema = 'feed_test_' + uuid4().hex
        engine = create_async_engine(TEST_URL, connect_args={'server_settings': {'search_path': f'{schema},public'}})
        self.addAsyncCleanup(engine.dispose)
        async with engine.begin() as conn:
            await conn.exec_driver_sql(f'CREATE SCHEMA {schema}')
            await conn.exec_driver_sql(f'CREATE EXTENSION IF NOT EXISTS vector WITH SCHEMA {schema}')
            await conn.run_sync(lambda sync: Base.metadata.create_all(sync, checkfirst=False))

        async def drop_fixture():
            async with engine.begin() as conn:
                await conn.exec_driver_sql(f'DROP SCHEMA {schema} CASCADE')

        self.addAsyncCleanup(drop_fixture)
        self.sessions = async_sessionmaker(engine, expire_on_commit=False)
        self.rank = AsyncMock(side_effect=AssertionError('unexpected re-ranking'))

    def client(self):
        app = FastAPI()
        app.include_router(router)
        app.state.recommender = Mock(rank=self.rank)

        async def session():
            async with self.sessions.begin() as db:
                yield db

        app.dependency_overrides[get_session] = session
        client = httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url='https://test')
        self.addAsyncCleanup(client.aclose)
        return client

    async def seed(self, rows, *, retired=()):
        async with self.sessions.begin() as db:
            await db.execute(insert(Film), [dict(
                id=i, title=str(i), original_title=str(i), release_year=2000, overview='Test',
                original_language='en', vote_average=8.0, popularity=pop, vote_count=votes,
            ) for i, pop, votes in rows])
            await db.execute(insert(FilmFeatures), [dict(
                film_id=i, features=[0.] * FEATURE_DIM, cleaned={}, weighted_numeric=[0.] * 6,
            ) for i, _, _ in rows if i not in retired])

    async def test_popular_pagination_replay_live_status_and_profile_isolation(self):
        await self.seed([(19, 7, 9), (72, 9, 10), (50, 7, 20), (90, 9, 10),
                         (11, 6, 2), (4, 7, 20), (99, 99, 9)], retired={99})
        first = self.client()
        page1 = await first.get(FEED, params={'limit': 2})
        self.assertEqual(ids(page1), [72, 90])
        self.assertTrue(all(f['library_status'] is None for f in page1.json()))
        self.assertIn('no-store', page1.headers['cache-control'])
        self.assertIn('httponly', page1.headers['set-cookie'].lower())
        token = page1.headers[NEXT]
        for film_id, status in [(72, 'watched'), (4, 'to_watch')]:
            self.assertEqual((await first.put(f'/library/{film_id}', json={'status': status})).status_code, 204)

        # New app/engine and a new connection, same browser. Neither navigation
        # nor writes invalidate the persisted order, but badges are live.
        resumed = self.client()
        resumed.cookies.update(first.cookies)
        replay = await resumed.get(FEED, params={'limit': 2})
        self.assertEqual(ids(replay), [72, 90])
        self.assertEqual([f['library_status'] for f in replay.json()], ['watched', None])
        self.assertEqual(replay.headers[NEXT], token)
        page2 = await resumed.get(FEED, params={'limit': 1, 'cursor': token})
        self.assertEqual(ids(page2), [4])
        self.assertEqual(page2.json()[0]['library_status'], 'to_watch')
        # Exact multiple on this last request: full page, no spurious cursor.
        page3 = await resumed.get(FEED, params={'limit': 3, 'cursor': page2.headers[NEXT]})
        self.assertEqual(ids(page3), [50, 19, 11])
        self.assertNotIn(NEXT, page3.headers)
        self.assertEqual((await resumed.delete('/library/72')).status_code, 204)
        replay = await resumed.get(FEED, params={'limit': 2})
        self.assertIsNone(replay.json()[0]['library_status'])
        self.assertEqual(replay.headers[NEXT], token)

        other = self.client()
        await other.get('/library', params={'status': 'watched'})  # profile with no feed yet
        foreign = await other.get(FEED, params={'cursor': token})
        self.assertEqual(foreign.status_code, 409)
        async with self.sessions() as db:
            self.assertEqual(await db.scalar(select(func.count()).select_from(RecommendationFeed)), 1)
        cold = await other.get(FEED)
        self.assertEqual(ids(cold), [72, 90, 4, 50, 19, 11])
        self.assertTrue(all(f['library_status'] is None for f in cold.json()))
        self.assertNotIn(NEXT, cold.headers)
        self.assertEqual((await other.get(FEED, params={'cursor': token})).status_code, 409)
        self.rank.assert_not_awaited()

    async def test_refresh_replaces_version_uses_latest_rankable_seeds_and_all_exclusions(self):
        await self.seed([(i, 1, 1) for i in range(1, 41)] + [(99, 0, 0)], retired={99})
        client = self.client()
        old = (await client.get(FEED, params={'limit': 2})).headers[NEXT]
        profile = UUID(client.cookies[PROFILE_COOKIE])
        async with self.sessions.begin() as db:
            await db.execute(insert(LibraryEntry), [dict(
                profile_id=profile, film_id=i, status='watched' if i % 2 else 'to_watch',
                updated_at=datetime(2026, 1, 1, tzinfo=UTC) + timedelta(days=i),
            ) for i in [*range(1, 35), 99]])

        self.rank.side_effect = None
        self.rank.return_value = [40, 39, 38, 37, 36, 35]
        refreshed = await client.post(REFRESH, params={'limit': 2})
        self.assertEqual(ids(refreshed), [40, 39])
        self.assertIn('no-store', refreshed.headers['cache-control'])
        self.rank.assert_awaited_once()
        self.assertEqual(self.rank.await_args.args[1:], (list(range(34, 2, -1)), {*range(1, 35), 99}))
        self.assertEqual(self.rank.await_args.kwargs, {'limit': None})
        self.assertEqual((await client.get(FEED, params={'cursor': old})).status_code, 409)
        token = refreshed.headers[NEXT]
        end = await client.get(FEED, params={'cursor': token})
        self.assertEqual(ids(end), [38, 37, 36, 35])
        self.assertNotIn(NEXT, end.headers)
        invalid = feed._Cursor(feed._Cursor.decode(token).version, 6).encode()  # just past the last item
        for bad in [invalid, '', 'not-a-cursor']:
            self.assertEqual((await client.get(FEED, params={'cursor': bad})).status_code, 422)
        self.rank.assert_awaited_once()
        async with self.sessions() as db:
            self.assertEqual(await db.scalar(select(func.count()).select_from(RecommendationFeed)), 1)

    async def test_empty_snapshot_is_persisted_until_refresh(self):
        client = self.client()
        page = await client.get(FEED)
        self.assertEqual(ids(page), [])
        self.assertNotIn(NEXT, page.headers)
        await self.seed([(50, 1, 1)])
        self.assertEqual(ids(await client.get(FEED)), [])
        fresh = await client.post(REFRESH, params={'limit': 1})
        self.assertEqual(ids(fresh), [50])
        self.assertNotIn(NEXT, fresh.headers)
        self.rank.assert_not_awaited()

    async def test_racing_initial_reads_build_once_and_refresh_publishes_atomically(self):
        await self.seed([(i, 1, 1) for i in range(1, 6)])
        client = self.client()
        self.assertEqual((await client.put('/library/1', json={'status': 'to_watch'})).status_code, 204)
        self.rank.side_effect = None
        self.rank.return_value = [5, 4, 3, 2]
        reads = await asyncio.gather(*(client.get(FEED, params={'limit': 1}) for _ in range(4)))
        for page in reads:
            self.assertEqual(ids(page), [5])
        old, = {page.headers[NEXT] for page in reads}
        self.rank.assert_awaited_once()

        started, release = asyncio.Event(), asyncio.Event()

        async def rebuild(*args, **kwargs):
            started.set()
            await release.wait()
            return [2, 3, 4, 5]

        self.rank.side_effect = rebuild
        async with asyncio.timeout(15):
            refresh = asyncio.create_task(client.post(REFRESH, params={'limit': 1}))
            try:
                await started.wait()
                during = await client.get(FEED, params={'limit': 1, 'cursor': old})
                self.assertEqual(ids(during), [4])
            finally:
                release.set()
                after = await refresh
        self.assertEqual(ids(after), [2])
        self.assertNotEqual(after.headers[NEXT], old)
        self.assertEqual((await client.get(FEED, params={'cursor': old})).status_code, 409)
