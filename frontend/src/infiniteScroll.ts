import type { CollectionState, FilmCollection } from './collection'

// The manual Load more button doubles as the sentinel. A focused button stays
// under keyboard control, and a failed page never retries just because it is visible.
export function observeMore(collection: FilmCollection, state: CollectionState, button: HTMLButtonElement | null) {
  if (collection.view !== 'recommendations' || state.next === null || state.reading || state.pending || state.readError ||
    !button || typeof IntersectionObserver !== 'function') return

  let observing = true
  const observer = new IntersectionObserver((entries) => {
    if (observing && collection.snapshot === state && !button.matches(':focus') && entries.some((entry) => entry.isIntersecting)) {
      void collection.more()
    }
  }, { rootMargin: '0px 0px 300px 0px' })
  observer.observe(button)
  return () => { observing = false; observer.disconnect() }
}
