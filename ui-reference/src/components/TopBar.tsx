import { SearchIcon, DotIcon } from './icons'

type TopBarProps = {
  title: string
  subtitle: string
}

export function TopBar({ title, subtitle }: TopBarProps) {
  return (
    <header className="flex min-h-16 flex-wrap items-center justify-between gap-3 border-b border-[var(--border)] px-4 py-3 md:px-6">
      <div className="min-w-0">
        <p className="truncate text-[11px] font-semibold uppercase tracking-[0.08em] text-[var(--text-secondary)]">{subtitle}</p>
        <h1 className="truncate text-xl font-semibold tracking-[-0.015em] text-[var(--text-primary)]">{title}</h1>
      </div>

      <div className="flex flex-1 items-center justify-end gap-2 md:gap-3">
        <label className="relative hidden min-w-[220px] max-w-[340px] flex-1 items-center sm:flex">
          <SearchIcon className="pointer-events-none absolute left-3 h-4 w-4 text-[var(--text-secondary)]" />
          <input
            type="search"
            placeholder="Search sessions, phrases, or users"
            className="h-9 w-full rounded-lg border border-[var(--border)] bg-[var(--surface-soft)] pl-9 pr-3 text-sm text-[var(--text-primary)] outline-none transition-all duration-200 placeholder:text-[var(--text-secondary)] focus:border-[var(--accent-soft)] focus:ring-2 focus:ring-[var(--accent-ring)]"
          />
        </label>

        <span className="hidden items-center gap-1.5 rounded-full border border-[var(--border)] px-2.5 py-1 text-[11px] font-medium text-[var(--text-secondary)] md:inline-flex">
          <DotIcon className="h-2 w-2 text-[var(--success)]" />
          System healthy
        </span>

        <button
          type="button"
          className="inline-flex h-9 items-center rounded-lg border border-[var(--border)] px-3 text-sm font-medium text-[var(--text-primary)] transition-all duration-200 hover:-translate-y-px hover:border-[var(--border-strong)] hover:bg-[var(--surface-soft)]"
        >
          GK
        </button>
      </div>
    </header>
  )
}
