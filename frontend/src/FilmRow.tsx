import { useState } from 'react'
import type { Film, View } from './api'
import type { Action, Change } from './collection'
import Icon from './Icon'
import type { IconName } from './Icon'
import { views } from './views'

const actions: Record<View, readonly Action[]> = {
  recommendations: ['to_watch', 'watched'],
  to_watch: ['watched', 'remove'],
  watched: ['to_watch', 'remove'],
}
const icons: Record<Action, IconName> = { to_watch: 'bookmark', watched: 'watched', remove: 'remove' }

function runtimeLabel(minutes: number) {
  const h = Math.floor(minutes / 60)
  const m = minutes % 60
  return [h && `${h}h`, m && `${m}m`].filter(Boolean).join(' ')
}

function Poster({ film }: { film: Film }) {
  const [failed, setFailed] = useState<string | null>(null)
  const path = film.poster_path
  return (
    <div className="poster" aria-hidden="true">
      <div className="poster-fallback"><Icon name="films" /><span>No poster</span></div>
      {path?.startsWith('/') && failed !== path && (
        <img src={`https://image.tmdb.org/t/p/w185${path}`} width="92" height="138" alt=""
          loading="lazy" decoding="async" referrerPolicy="no-referrer" onError={() => setFailed(path)} />
      )}
    </div>
  )
}

function Synopsis({ film }: { film: Film }) {
  const [expanded, setExpanded] = useState(false)
  const text = film.overview.trim()
  if (!text) return null
  const shortened = text.length > 172
  const excerpt = shortened ? `${text.slice(0, 164).replace(/\s+\S*$/, '').trimEnd()}…` : text
  return (
    <p className="synopsis">
      <span id={`synopsis-${film.id}`}>{expanded ? text : excerpt}</span>
      {shortened && <>{' '}<button type="button" className="text-action" aria-expanded={expanded}
        aria-controls={`synopsis-${film.id}`} aria-label={`${expanded ? 'Less' : 'More'} about ${film.title}`}
        onClick={() => setExpanded(!expanded)}>{expanded ? 'Less' : 'More'}</button></>}
    </p>
  )
}

interface Props {
  film: Film
  index: number
  view: View
  busy: boolean
  pending: Change | null
  failed: boolean
  onChange: (film: Film, action: Action) => void
}

export default function FilmRow({ film, index, view, busy, pending, failed, onChange }: Props) {
  const status = view === 'recommendations' ? film.library_status : null
  const original = film.original_title.trim()
  const differentTitle = original.toLocaleLowerCase() !== film.title.trim().toLocaleLowerCase()
  return (
    <li className="film-row" data-film={film.id}>
      <span className="row-number" aria-hidden="true">{String(index + 1).padStart(2, '0')}</span>
      <Poster film={film} />
      <div className="film-copy">
        <h3 tabIndex={-1} dir="auto">{film.title}</h3>
        {original && differentTitle && (
          <p className="original-title" lang={film.original_language || undefined} dir="auto">
            <span className="sr-only" lang="en">Original title: </span>{original}
          </p>
        )}
        <div className="film-meta">
          {film.release_year > 0 && <span>{film.release_year}</span>}
          {film.runtime !== null && film.runtime > 0 && <span>{runtimeLabel(film.runtime)}</span>}
          {film.genres.length > 0 && <span>{film.genres.join(' / ')}</span>}
          {film.vote_count > 0 && (
            <span className="rating" title={`${film.vote_count.toLocaleString()} votes`}>
              <Icon name="star" /><span className="sr-only">Rating: </span>{film.vote_average.toFixed(1)}
              <span className="sr-only"> out of 10, from {film.vote_count.toLocaleString()} votes</span>
            </span>
          )}
          {status && <span className="library-status"><Icon name={views[status].icon} />
            {status === 'watched' ? 'Marked watched' : 'Saved to To-watch'}
          </span>}
        </div>
        <Synopsis film={film} />
      </div>
      <div className="film-actions" role="group" aria-label={`Actions for ${film.title}`}>
        {actions[view].map((action, i) => {
          const inProgress = pending?.id === film.id && pending.action === action
          const label = action === 'remove' ? 'Remove' : views[action].title
          const current = action === status
          const description = current ? `${film.title} is already in ${label}`
            : action === 'remove' ? `Remove ${film.title} from ${views[view].title}`
            : action === 'watched' ? `Mark ${film.title} as Watched` : `Add ${film.title} to To-watch`
          return (
            <button type="button" className={`button ${i === 0 ? 'primary' : 'secondary'}${current ? ' current-status' : ''}`} key={action}
              aria-label={description} aria-disabled={busy || current} aria-describedby={failed ? `failure-${film.id}` : undefined}
              onClick={() => { if (!busy && !current) onChange(film, action) }}>
              <Icon name={icons[action]} />{inProgress ? (action === 'remove' ? 'Removing…' : 'Saving…') : label}
            </button>
          )
        })}
        {failed && <p className="action-error" role="alert" id={`failure-${film.id}`}>Change not saved. Try again.</p>}
      </div>
    </li>
  )
}
