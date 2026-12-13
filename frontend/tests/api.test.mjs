import assert from 'node:assert/strict'
import { test } from 'node:test'
import { getFilms, updateLibrary } from '../src/api.ts'

test('shares the first read and waits for the profile response before reading another list', async (t) => {
  const firstStarted = Promise.withResolvers()
  const firstResponse = Promise.withResolvers()
  const calls = []
  t.mock.method(globalThis, 'fetch', (url, options) => {
    calls.push(url)
    assert.equal(options.credentials, 'same-origin')
    if (calls.length === 1) {
      firstStarted.resolve()
      return firstResponse.promise
    }
    return Promise.resolve(Response.json([]))
  })

  const first = getFilms('recommendations')
  assert.equal(getFilms('recommendations'), first)
  const next = getFilms('to_watch', 20)
  await firstStarted.promise
  assert.deepEqual(calls, ['/api/recommendations?limit=20'])
  firstResponse.resolve(Response.json([]))
  await Promise.all([first, next])
  assert.deepEqual(calls, ['/api/recommendations?limit=20', '/api/library?status=to_watch&limit=20&offset=20'])
})

test('does not reuse a pre-write recommendation request and accepts bodyless library responses', async (t) => {
  const calls = []
  t.mock.method(globalThis, 'fetch', async (path, { method = 'GET', body, headers }) => {
    calls.push([method, path, body])
    if (method === 'PUT') assert.equal(headers['Content-Type'], 'application/json')
    return method === 'GET' ? Response.json([]) : new Response(null, { status: 204 })
  })
  const before = getFilms('recommendations')
  const saved = updateLibrary(8, 'watched')
  const after = getFilms('recommendations')
  assert.notEqual(before, after)
  await Promise.all([before, saved, after])
  await updateLibrary(8, null)
  assert.deepEqual(calls, [
    ['GET', '/api/recommendations?limit=20', undefined],
    ['PUT', '/api/library/8', '{"status":"watched"}'],
    ['GET', '/api/recommendations?limit=20', undefined],
    ['DELETE', '/api/library/8', undefined],
  ])
})

test('a failed or malformed response does not poison subsequent reads', async (t) => {
  const responses = [new Response(null, { status: 503 }), Response.json({}), Response.json([])]
  t.mock.method(globalThis, 'fetch', async () => responses.shift())
  await assert.rejects(getFilms('watched'), /503/)
  await assert.rejects(getFilms('watched'), /list of films/)
  assert.deepEqual(await getFilms('watched'), [])
})
