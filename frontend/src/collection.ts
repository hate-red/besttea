import { FilmServiceError, getLibrary, getRecommendations, PAGE_SIZE, refreshRecommendations, updateLibrary } from './api.ts'
import type { Film, LibraryStatus, View } from './api.ts'

export type Action = LibraryStatus | 'remove'
export interface Change { id: number; action: Action }
type Read = 'initial' | 'more' | 'refresh'

export interface CollectionState {
  films: Film[] | null
  next: string | number | null // opaque feed cursor, library offset, or end of list
  reading: Read | null
  readError: { operation: Read; status?: number } | null
  pending: Change | null
  failedId: number | null
}

type Listener = (next: CollectionState, previous: CollectionState) => void

function appendDistinct(existing: Film[], page: Film[]) {
  const ids = new Set(existing.map((film) => film.id))
  const result = [...existing]
  for (const film of page) {
    if (!ids.has(film.id)) {
      result.push(film)
      ids.add(film.id)
    }
  }
  return result
}

// One session per mounted view. Its synchronous busy check also covers events that
// arrive before React has rendered a pending read/write. Detached sessions cannot
// publish to another view; StrictMode reconnects to the same in-flight initial GET.
export class FilmCollection {
  readonly view: View
  private state: CollectionState = {
    films: null, next: null, reading: null, readError: null, pending: null, failedId: null,
  }
  private listener: Listener | null = null

  constructor(view: View) { this.view = view }

  get snapshot() { return this.state }
  get busy() { return this.state.reading !== null || this.state.pending !== null }

  connect(listener: Listener) {
    this.listener = listener
    listener(this.state, this.state)
    if (!this.state.readError) void this.open()
    return () => { this.listener = null }
  }

  private publish(patch: Partial<CollectionState>) {
    const previous = this.state
    this.state = { ...previous, ...patch }
    this.listener?.(this.state, previous)
  }

  open() {
    if (this.state.films === null) return this.read('initial')
  }

  more() {
    if (this.state.next !== null) return this.read('more')
  }

  refresh() {
    if (this.view === 'recommendations') return this.read('refresh')
  }

  private async read(operation: Read) {
    if (this.busy) return
    const { films, next } = this.state
    this.publish({ reading: operation, readError: null, failedId: null })

    let rows: Film[]
    let continuation: CollectionState['next']
    try {
      if (this.view === 'recommendations') {
        const cursor = operation === 'more' && typeof next === 'string' ? next : null
        const page = operation === 'refresh' ? await refreshRecommendations() : await getRecommendations(cursor)
        if (cursor !== null && page.nextCursor === cursor) throw new Error('Film service repeated a cursor')
        rows = page.films
        continuation = page.nextCursor
      } else {
        const offset = operation === 'more' && typeof next === 'number' ? next : 0
        const page = await getLibrary(this.view, offset)
        rows = page.films
        continuation = rows.length === PAGE_SIZE ? offset + rows.length : null
      }
    } catch (error) {
      this.publish({ reading: null, readError: { operation, status: error instanceof FilmServiceError ? error.status : undefined } })
      return // Keep both the visible rows and their continuation for explicit retry.
    }
    this.publish({ films: appendDistinct(operation === 'more' ? films ?? [] : [], rows), next: continuation, reading: null })
  }

  async change(film: Film, action: Action) {
    const { films, next } = this.state
    const status = action === 'remove' ? null : action
    if (this.busy || !films?.includes(film) || (this.view === 'recommendations' && film.library_status === status)) return false

    this.publish({ pending: { id: film.id, action }, failedId: null })
    try {
      await updateLibrary(film.id, status)
    } catch {
      this.publish({ pending: null, failedId: film.id })
      return false
    }

    if (this.view === 'recommendations') {
      this.publish({ pending: null, films: films.map((item) => item.id === film.id ? { ...item, library_status: status } : item) })
    } else {
      const remaining = films.filter((item) => item.id !== film.id)
      this.publish({ pending: null, films: remaining, next: typeof next === 'number' ? Math.max(0, next - 1) : null })
      if (!remaining.length && this.listener && this.state.next !== null) void this.more()
    }
    return true
  }
}
