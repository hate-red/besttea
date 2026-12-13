import { useEffect, useRef, useState } from 'react'
import type { MouseEvent } from 'react'
import type { View } from './api'
import logo from './assets/logo.png'
import filmStrip from './assets/film-strip.svg'
import FilmList from './FilmList'
import Icon from './Icon'
import { currentView, navigation, views } from './views'

export default function App() {
  const [view, setView] = useState<View>(currentView)
  const previous = useRef(view)
  const heading = useRef<HTMLHeadingElement>(null)
  const page = views[view]

  useEffect(() => {
    const onPopState = () => setView(currentView())
    window.addEventListener('popstate', onPopState)
    return () => window.removeEventListener('popstate', onPopState)
  }, [])

  useEffect(() => {
    document.title = `${page.title} · Besttea`
    if (previous.current !== view) {
      heading.current?.focus({ preventScroll: true })
      window.scrollTo(0, 0)
      previous.current = view
    }
  }, [page.title, view])

  function navigate(event: MouseEvent<HTMLAnchorElement>, next: View) {
    if (event.button !== 0 || event.metaKey || event.ctrlKey || event.altKey || event.shiftKey) return
    event.preventDefault()
    if (next === view) return
    window.history.pushState(null, '', views[next].path)
    setView(next)
  }

  return (
    <>
      <a className="skip-link" href="#content">Skip to films</a>
      <header className="site-header">
        <div className="container header-inner">
          <a className="brand" href="/" onClick={(event) => navigate(event, 'recommendations')}>
            <img src={logo} width="34" height="34" alt="" /> Besttea
          </a>
          <nav className="nav" aria-label="Main">
            {navigation.map((item) => (
              <a key={item} href={views[item].path} onClick={(event) => navigate(event, item)}
                aria-current={view === item ? 'page' : undefined}>
                <Icon name={views[item].icon} />{views[item].title}
              </a>
            ))}
          </nav>
        </div>
      </header>
      <main className="container" id="content" tabIndex={-1}>
        <header className="masthead">
          <img className="masthead-art" src={filmStrip} alt="" />
          <h1 ref={heading} tabIndex={-1}>{page.title}</h1>
        </header>
        <FilmList key={view} view={view} navigate={navigate} />
      </main>
    </>
  )
}
