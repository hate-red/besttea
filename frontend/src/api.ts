export type LibraryStatus = 'to_watch' | 'watched'
export type View = 'recommendations' | LibraryStatus

export interface Film {
  id: number
  title: string
  original_title: string
  release_year: number
  runtime: number | null
  genres: string[]
  overview: string
  original_language: string
  vote_average: number
  vote_count: number
  poster_path: string | null
  // Recommendations include the current status; library listings need not repeat it.
  library_status?: LibraryStatus | null
}

interface FilmPage {
  films: Film[]
  nextCursor: string | null
}

export class FilmServiceError extends Error {
  readonly status: number

  constructor(status: number) {
    super(`Film service returned ${status}`)
    this.status = status
  }
}

export const PAGE_SIZE = 20

// The first API response may set the profile cookie. Queue requests even if the
// user switches tabs immediately, and share identical pending reads (StrictMode).
let tail: Promise<void> = Promise.resolve()
const reads = new Map<string, Promise<FilmPage>>()

function enqueue<T>(work: () => Promise<T>): Promise<T> {
  const result = tail.then(work)
  tail = result.then(() => {}, () => {})
  return result
}

async function request(path: string, init?: RequestInit) {
  const response = await fetch(`/api/${path}`, {
    credentials: 'same-origin',
    cache: 'no-store',
    // A worker's first personalized request may need to encode the whole catalog.
    signal: AbortSignal.timeout(path.startsWith('recommendations') ? 90_000 : 20_000),
    ...init,
  })
  if (!response.ok) throw new FilmServiceError(response.status)
  return response
}

async function fetchPage(path: string, init?: RequestInit): Promise<FilmPage> {
  const response = await request(path, init)
  const data: unknown = await response.json()
  if (!Array.isArray(data)) throw new Error('Expected a list of films')
  return { films: data as Film[], nextCursor: response.headers.get('X-Next-Cursor') }
}

function readPage(path: string): Promise<FilmPage> {
  const pending = reads.get(path)
  if (pending) return pending

  const result = enqueue(() => fetchPage(path))
  reads.set(path, result)
  const forget = () => { if (reads.get(path) === result) reads.delete(path) }
  void result.then(forget, forget)
  return result
}

export function getRecommendations(cursor: string | null = null) {
  const query = new URLSearchParams({ limit: String(PAGE_SIZE) })
  if (cursor !== null) query.set('cursor', cursor)
  return readPage(`recommendations?${query}`)
}

export function refreshRecommendations() {
  reads.clear() // Never share an outstanding GET across a change of feed.
  return enqueue(() => fetchPage(`recommendations/refresh?limit=${PAGE_SIZE}`, { method: 'POST' }))
}

export function getLibrary(status: LibraryStatus, offset = 0) {
  return readPage(`library?status=${status}&limit=${PAGE_SIZE}&offset=${offset}`)
}

export function updateLibrary(id: number, status: LibraryStatus | null): Promise<void> {
  // Reads requested after this write must reflect the change.
  reads.clear()
  return enqueue(async () => {
    await request(`library/${id}`, status === null ? { method: 'DELETE' } : {
      method: 'PUT',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ status }),
    })
  })
}
