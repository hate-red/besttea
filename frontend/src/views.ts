import type { View } from './api'
import type { IconName } from './Icon'

export const views = {
  recommendations: { title: 'Recommendations', path: '/', icon: 'films' },
  to_watch: { title: 'To-watch', path: '/to-watch', icon: 'bookmark' },
  watched: { title: 'Watched', path: '/watched', icon: 'watched' },
} as const satisfies Record<View, { title: string; path: string; icon: IconName }>

export const navigation: View[] = ['recommendations', 'to_watch', 'watched']

export function currentView(): View {
  const path = window.location.pathname.replace(/\/+$/, '') || '/'
  return navigation.find((view) => views[view].path === path) ?? 'recommendations'
}
