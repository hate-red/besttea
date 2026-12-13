const paths = {
  films: 'M2.5 4.5h15v11h-15z M2.5 7.5h15 M6 4.5v3m4-3v3m4-3v3',
  bookmark: 'M4.5 2.5h11v15L10 14l-5.5 3.5z',
  watched: 'M2.5 10l5 5 10-11',
  refresh: 'M16.5 8a6.7 6.7 0 1 0 .1 4.2 M16.5 3v5h-5',
  remove: 'M3.5 5.5h13 M7.5 5.5v-3h5v3 M5.5 5.5l.8 12h7.4l.8-12 M8.7 8.5v6m2.6-6v6',
  star: 'm10 2.7 2.2 4.5 5 .7-3.6 3.5.9 5-4.5-2.4-4.5 2.4.9-5-3.6-3.5 5-.7z',
  warning: 'm10 2.5 8 14h-16z M10 7v4.5 M10 13.5v1',
  arrow: 'M3 10h13m-5.5-5.5L16 10l-5.5 5.5',
  plus: 'M10 3v14 M3 10h14',
}

export type IconName = keyof typeof paths

export default function Icon({ name, className }: { name: IconName; className?: string }) {
  return (
    <svg className={`icon ${className ?? ''}`} viewBox="0 0 20 20" width="20" height="20"
      aria-hidden="true" focusable="false" fill="none" stroke="currentColor" strokeWidth="1.6">
      <path d={paths[name]} />
    </svg>
  )
}
