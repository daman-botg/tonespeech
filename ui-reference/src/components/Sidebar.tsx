import type { ReactNode } from 'react'
import { CollapseIcon } from './icons'

export type NavItem = {
  id: string
  label: string
  icon: ReactNode
  active?: boolean
  badge?: string
}

type SidebarProps = {
  collapsed: boolean
  onToggle: () => void
  items: NavItem[]
}

export function Sidebar({ collapsed, onToggle, items }: SidebarProps) {
  return (
    <aside
      className={[
        'flex w-full shrink-0 flex-col rounded-2xl border border-[var(--border)] bg-[var(--surface)] transition-[width] duration-200 md:h-[calc(100vh-3rem)]',
        collapsed ? 'md:w-[78px]' : 'md:w-[228px]',
      ].join(' ')}
    >
      <div className="flex h-14 items-center border-b border-[var(--border)] px-3">
        <button
          type="button"
          onClick={onToggle}
          className="inline-flex h-8 w-8 items-center justify-center rounded-lg border border-[var(--border)] text-[var(--text-secondary)] transition-all duration-200 hover:-translate-y-px hover:border-[var(--border-strong)] hover:text-[var(--text-primary)]"
          aria-label={collapsed ? 'Expand sidebar' : 'Collapse sidebar'}
        >
          <CollapseIcon className={['h-4 w-4 transition-transform duration-200', collapsed ? '' : 'rotate-180'].join(' ')} />
        </button>
        {!collapsed ? (
          <div className="ml-3 min-w-0">
            <p className="truncate text-[11px] font-semibold uppercase tracking-[0.08em] text-[var(--text-secondary)]">ToneSpeech</p>
            <p className="truncate text-sm font-medium text-[var(--text-primary)]">Ops Console</p>
          </div>
        ) : null}
      </div>

      <nav className="flex flex-wrap gap-1 p-2 md:flex-1 md:flex-col md:gap-1.5 md:p-2.5">
        {items.map((item) => (
          <button
            key={item.id}
            type="button"
            className={[
              'inline-flex min-h-9 items-center gap-2 rounded-lg border px-2.5 text-left transition-all duration-200 hover:-translate-y-px',
              collapsed ? 'justify-center md:w-full' : 'w-full',
              item.active
                ? 'border-[var(--accent-soft)] bg-[var(--accent-soft)] text-[var(--text-primary)]'
                : 'border-transparent text-[var(--text-secondary)] hover:border-[var(--border)] hover:bg-[var(--surface-soft)] hover:text-[var(--text-primary)]',
            ].join(' ')}
          >
            <span className="h-4 w-4 shrink-0">{item.icon}</span>
            {!collapsed ? <span className="truncate text-sm font-medium">{item.label}</span> : null}
            {!collapsed && item.badge ? (
              <span className="ml-auto rounded-full border border-[var(--border)] px-2 py-0.5 text-[11px] text-[var(--text-secondary)]">{item.badge}</span>
            ) : null}
          </button>
        ))}
      </nav>

      <div className="flex items-center justify-between border-t border-[var(--border)] px-3 py-3">
        {!collapsed ? (
          <div>
            <p className="text-xs font-medium text-[var(--text-primary)]">Team workspace</p>
            <p className="text-[11px] text-[var(--text-secondary)]">ASL Lab • Production</p>
          </div>
        ) : null}
        <span className="inline-flex h-2.5 w-2.5 rounded-full bg-[var(--success)]" aria-hidden="true" />
      </div>
    </aside>
  )
}
