type IconProps = {
  className?: string
}

export function GridIcon({ className }: IconProps) {
  return (
    <svg className={className} viewBox="0 0 20 20" fill="none" stroke="currentColor" strokeWidth="1.6" aria-hidden="true">
      <rect x="2.5" y="2.5" width="6" height="6" rx="1.5" />
      <rect x="11.5" y="2.5" width="6" height="6" rx="1.5" />
      <rect x="2.5" y="11.5" width="6" height="6" rx="1.5" />
      <rect x="11.5" y="11.5" width="6" height="6" rx="1.5" />
    </svg>
  )
}

export function PulseIcon({ className }: IconProps) {
  return (
    <svg className={className} viewBox="0 0 20 20" fill="none" stroke="currentColor" strokeWidth="1.6" aria-hidden="true">
      <path d="M2.5 10h3.6l1.8-3.6 3 7.2 1.8-3.6h4.8" strokeLinecap="round" strokeLinejoin="round" />
    </svg>
  )
}

export function QueueIcon({ className }: IconProps) {
  return (
    <svg className={className} viewBox="0 0 20 20" fill="none" stroke="currentColor" strokeWidth="1.6" aria-hidden="true">
      <rect x="3" y="4" width="14" height="3" rx="1.2" />
      <rect x="3" y="8.5" width="10" height="3" rx="1.2" />
      <rect x="3" y="13" width="7" height="3" rx="1.2" />
    </svg>
  )
}

export function ChartIcon({ className }: IconProps) {
  return (
    <svg className={className} viewBox="0 0 20 20" fill="none" stroke="currentColor" strokeWidth="1.6" aria-hidden="true">
      <path d="M3 16.5h14" strokeLinecap="round" />
      <path d="M4.5 13.5 8 10l2.4 2.4 4.8-5" strokeLinecap="round" strokeLinejoin="round" />
      <circle cx="4.5" cy="13.5" r="1" fill="currentColor" stroke="none" />
      <circle cx="8" cy="10" r="1" fill="currentColor" stroke="none" />
      <circle cx="10.4" cy="12.4" r="1" fill="currentColor" stroke="none" />
      <circle cx="15.2" cy="7.4" r="1" fill="currentColor" stroke="none" />
    </svg>
  )
}

export function CogIcon({ className }: IconProps) {
  return (
    <svg className={className} viewBox="0 0 20 20" fill="none" stroke="currentColor" strokeWidth="1.5" aria-hidden="true">
      <path d="M10 2.5v2.1M10 15.4v2.1M4.6 4.6l1.5 1.5M13.9 13.9l1.5 1.5M2.5 10h2.1M15.4 10h2.1M4.6 15.4l1.5-1.5M13.9 6.1l1.5-1.5" strokeLinecap="round" />
      <circle cx="10" cy="10" r="3.2" />
    </svg>
  )
}

export function SearchIcon({ className }: IconProps) {
  return (
    <svg className={className} viewBox="0 0 20 20" fill="none" stroke="currentColor" strokeWidth="1.7" aria-hidden="true">
      <circle cx="9" cy="9" r="5.5" />
      <path d="m13.2 13.2 3.4 3.4" strokeLinecap="round" />
    </svg>
  )
}

export function CollapseIcon({ className }: IconProps) {
  return (
    <svg className={className} viewBox="0 0 20 20" fill="none" stroke="currentColor" strokeWidth="1.8" aria-hidden="true">
      <path d="m12.8 4.5-4.6 5.5 4.6 5.5" strokeLinecap="round" strokeLinejoin="round" />
    </svg>
  )
}

export function DotIcon({ className }: IconProps) {
  return (
    <svg className={className} viewBox="0 0 8 8" fill="currentColor" aria-hidden="true">
      <circle cx="4" cy="4" r="3.2" />
    </svg>
  )
}
