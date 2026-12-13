import { useEffect, useLayoutEffect, useRef, useState } from 'react'
import type { MouseEvent, ReactNode } from 'react'
import type { Film, View } from './api'
import { FilmCollection } from './collection'
import type { Action } from './collection'
import FilmRow from './FilmRow'
import { observeMore } from './infiniteScroll'
import Icon from './Icon'
import type { IconName } from './Icon'
import { views } from './views'

function StatePanel({ icon, title, children }: { icon: IconName; title: string; children: ReactNode }) {
  return (
    <div className="state-panel">
      <span className="state-icon"><Icon name={icon} /></span>
      <h3>{title}</h3>
      {children}
    </div>
  )
}

function LoadingRows() {
  return (
    <div className="loading-rows" aria-hidden="true">
      {[0, 1, 2].map((n) => <div className="loading-row" key={n}>
        <div className="loading-poster" /><div className="loading-lines"><i /><i /><i /></div>
      </div>)}
    </div>
  )
}

interface Props {
  view: View
  navigate: (event: MouseEvent<HTMLAnchorElement>, next: View) => void
}

export default function FilmList({ view, navigate }: Props) {
  const [collection] = useState(() => new FilmCollection(view))
  const [state, setState] = useState(collection.snapshot)
  const { films, next, reading, readError, pending, failedId } = state
  const [notice, setNotice] = useState('')
  const list = useRef<HTMLOListElement>(null)
  const listHeading = useRef<HTMLHeadingElement>(null)
  const moreButton = useRef<HTMLButtonElement>(null)
  const manualMore = useRef(false)
  const focusNew = useRef<number | null>(null)
  const busy = reading !== null || pending !== null

  useEffect(() => collection.connect((current, previous) => {
    if (current.films !== null && current.films !== previous.films) {
      if (previous.reading === 'more' && moreButton.current && moreButton.current === document.activeElement &&
        (manualMore.current || current.next === null)) {
        focusNew.current = current.films[previous.films?.length ?? 0]?.id ?? null
        if (focusNew.current === null && current.next === null) {
          const target = list.current?.lastElementChild?.querySelector('h3') ?? listHeading.current
          target?.focus({ preventScroll: true })
        }
      }
      const focused = document.activeElement?.closest<HTMLElement>('[data-film]')
      if (focused && list.current?.contains(focused) && !current.films.some((f) => String(f.id) === focused.dataset.film)) {
        const neighbor = previous.pending ? focused.nextElementSibling ?? focused.previousElementSibling : null
        const target = neighbor?.querySelector('h3') ?? listHeading.current
        target?.focus({ preventScroll: true })
      }
    }
    if (previous.reading === 'more' && !current.reading) manualMore.current = false
    setState(current)
  }), [collection])

  useLayoutEffect(() => {
    if (focusNew.current !== null && (document.activeElement === moreButton.current || document.activeElement === document.body)) {
      list.current?.querySelector<HTMLHeadingElement>(`[data-film="${focusNew.current}"] h3`)?.focus()
    }
    focusNew.current = null
  }, [films])

  useEffect(() => observeMore(collection, state, moreButton.current), [collection, state])

  useEffect(() => {
    if (!notice) return
    const timer = window.setTimeout(() => setNotice(''), 5500)
    return () => window.clearTimeout(timer)
  }, [notice])

  function loadMore() {
    if (busy || state !== collection.snapshot) return
    manualMore.current = true
    void collection.more()
  }

  async function change(film: Film, action: Action) {
    if (busy || state !== collection.snapshot) return
    setNotice('')
    if (await collection.change(film, action)) {
      setNotice(action === 'remove' ? `Removed “${film.title}” from ${views[view].title}.`
        : `Added “${film.title}” to ${views[action].title}.`)
    }
  }

  const empty = films !== null && films.length === 0 && next === null
  const cursorProblem = view === 'recommendations' && (readError?.status === 409 || readError?.status === 422)
  const count = films === null ? (!readError ? 'Loading…' : '')
    : `${films.length} ${view === 'recommendations' ? (films.length === 1 ? 'film' : 'films') : 'shown'}`
  const other: View = view === 'recommendations' ? 'to_watch' : 'recommendations'

  return (
    <section className="collection" aria-labelledby="film-list-heading">
      <div className="toolbar">
        <div className="list-label">
          <h2 id="film-list-heading" ref={listHeading} tabIndex={-1}>Film list</h2>
          {count && <span className="list-count">{count}</span>}
        </div>
        {view === 'recommendations' && <button className="button refresh" type="button" id="refresh-feed" aria-disabled={busy}
          onClick={() => { if (!busy && state === collection.snapshot) void collection.refresh() }}>
          <Icon name="refresh" className={reading === 'refresh' ? 'spinning' : undefined} />
          {reading === 'refresh' ? 'Refreshing…' : 'Refresh'}
        </button>}
      </div>
      <p className="sr-only" role="status">{pending ? 'Saving change…' : reading
        ? (reading === 'more' ? 'Loading more films…' : 'Loading films…') : films ? `${count}.` : ''}</p>
      {films === null && !readError && <LoadingRows />}
      {films === null && readError && <StatePanel icon="warning" title="Films couldn’t load">
        <p role="alert">Couldn’t load the film list. Check your connection and try again.</p>
        <button className="button primary" type="button" onClick={() => {
          listHeading.current?.focus({ preventScroll: true })
          void collection.open()
        }}><Icon name="refresh" />Try again</button>
      </StatePanel>}
      {empty && !reading && !readError && (
        <StatePanel icon={views[view].icon} title={view === 'recommendations'
          ? 'No recommendations right now' : `No films in ${views[view].title} yet`}>
          <p>{view === 'recommendations' ? 'Check back for more films, or open your To-watch list.'
            : view === 'to_watch' ? 'Save a film from Recommendations to find it here.'
              : 'Mark a film as Watched from Recommendations or To-watch.'}</p>
          <a className="button primary" href={views[other].path} onClick={(event) => navigate(event, other)}>
            {view === 'recommendations' ? 'Open To-watch' : 'Browse recommendations'}<Icon name="arrow" />
          </a>
        </StatePanel>
      )}
      {films !== null && readError?.operation === 'refresh' && <p className="read-error" role="alert">
        Couldn’t refresh recommendations. Your current feed is unchanged. Select Refresh to try again.
      </p>}
      {films && films.length > 0 && (
        <ol className="film-list" role="list" ref={list} aria-busy={busy}>
          {films.map((film, index) => <FilmRow key={film.id} film={film} view={view} index={index} busy={busy}
            pending={pending} failed={failedId === film.id} onChange={change} />)}
        </ol>
      )}
      {next !== null && <div className="pagination">
        {readError?.operation === 'more' && <p className="read-error" role="alert">
          {cursorProblem ? <>{readError.status === 409 ? 'This feed was refreshed elsewhere.' : 'This page cursor is invalid.'}{' '}
            <a className="text-action" href="#refresh-feed">Go to Refresh</a> to start a new feed.</>
            : 'Couldn’t load more films. Try again.'}
        </p>}
        <button className="button secondary" type="button" ref={moreButton} aria-disabled={busy} onClick={loadMore}>
          <Icon name="plus" />{reading === 'more' ? 'Loading…' : readError?.operation === 'more' ? 'Retry loading more films' : 'Load more films'}
        </button>
      </div>}
      <div className="toast-region" role="status">{notice && <div className="toast"><Icon name="watched" />{notice}</div>}</div>
    </section>
  )
}
