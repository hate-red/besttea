"""Opt-in end-to-end checks against a running API with a seeded *test* catalog."""
import os
from uuid import uuid4

import httpx
import pytest

URL = os.environ.get('BESTTEA_TEST_API')
pytestmark = pytest.mark.skipif(not URL, reason='set BESTTEA_TEST_API to a seeded test server')


def ids(client: httpx.Client, path: str) -> list[int]:
    response = client.get(path)
    response.raise_for_status()
    return [film['id'] for film in response.json()]


def test_personalization_and_browser_library():
    with httpx.Client(base_url=URL, timeout=180) as first, httpx.Client(base_url=URL) as second:
        initial = first.get('/recommendations?limit=3')
        initial.raise_for_status()
        assert 'httponly' in initial.headers['set-cookie'].lower()
        assert 'no-store' in initial.headers['cache-control']
        films = initial.json()
        assert len(films) == 3
        assert isinstance(films[0]['genres'], list) and 'embedding' not in films[0]
        a, b = films[0]['id'], films[1]['id']
        saved = '/library?status=to_watch'
        watched = '/library?status=watched'
        for _ in range(2):
            assert first.put(f'/library/{a}', json={'status': 'to_watch'}).status_code == 204
        assert first.put(f'/library/{b}', json={'status': 'watched'}).status_code == 204
        assert ids(first, saved) == [a]
        assert ids(first, watched) == [b]
        # Writes change row status but not this feed, even on a new page request.
        cold = ids(first, '/recommendations?limit=6')
        assert cold[:3] == [film['id'] for film in films]
        visible = first.get('/recommendations?limit=2').json()
        assert [f['library_status'] for f in visible] == ['to_watch', 'watched']
        cursor = initial.headers['X-Next-Cursor']
        following = first.get('/recommendations', params={'cursor': cursor, 'limit': 3})
        following.raise_for_status()
        assert [f['id'] for f in following.json()] == cold[3:]
        assert len(set(cold)) == 6

        fresh = first.post('/recommendations/refresh?limit=4')
        fresh.raise_for_status()
        recommended = [f['id'] for f in fresh.json()]
        assert len(set(recommended)) == 4 and {a, b}.isdisjoint(recommended)
        assert all(f['library_status'] is None for f in fresh.json())
        assert first.get('/recommendations', params={'cursor': cursor}).status_code == 409

        # Scroll well beyond the largest allowed single page. Limits may change
        # without changing the order, even with multiple seeds and rank fusion.
        larger_page = ids(first, '/recommendations?limit=100')
        next_cursor = fresh.headers['X-Next-Cursor']
        collected = recommended.copy()
        for _ in range(3):
            page = first.get('/recommendations', params={'limit': 40, 'cursor': next_cursor})
            page.raise_for_status()
            collected.extend(f['id'] for f in page.json())
            next_cursor = page.headers['X-Next-Cursor']
        assert collected[:100] == larger_page
        assert len(set(collected)) == len(collected) == 124
        assert {a, b}.isdisjoint(collected)

        # A different browser still sees popular films and cannot use our cursor.
        assert ids(second, '/recommendations?limit=3') == cold[:3]
        assert second.get('/recommendations', params={'cursor': next_cursor}).status_code == 409
        assert ids(second, saved) == ids(second, watched) == []
        assert second.delete(f'/library/{a}').status_code == 204
        assert ids(first, saved) == [a]

        assert first.put(f'/library/{a}', json={'status': 'watched'}).status_code == 204
        assert ids(first, saved) == []
        assert ids(first, watched) == [a, b]
        assert ids(first, watched + '&limit=1&offset=1') == [b]
        for film_id in (a, a, b):
            assert first.delete(f'/library/{film_id}').status_code == 204
        assert ids(first, '/recommendations?limit=4') == recommended
        reset = first.post('/recommendations/refresh?limit=2')
        reset.raise_for_status()
        assert [film['id'] for film in reset.json()] == [a, b]


def test_input_validation_and_unknown_cookie():
    with httpx.Client(base_url=URL) as client:
        unknown = str(uuid4())
        response = client.get('/library?status=watched', headers={'Cookie': f'besttea_profile={unknown}'})
        assert response.status_code == 200 and response.json() == []
        assert client.cookies['besttea_profile'] != unknown
        assert client.get('/recommendations?limit=0').status_code == 422
        assert client.post('/recommendations/refresh?limit=0').status_code == 422
        assert client.get('/recommendations?cursor=not-a-cursor').status_code == 422
        assert client.get('/library?status=all').status_code == 422
        assert client.get('/library?status=watched&offset=-1').status_code == 422
        assert client.put('/library/1', json={'status': 'liked'}).status_code == 422
        assert client.put('/library/2147483647', json={'status': 'watched'}).status_code == 404
