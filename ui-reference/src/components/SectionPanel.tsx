import type { ReactNode } from 'react'

type SectionPanelProps = {
  title: string
  description?: string
  action?: ReactNode
  children: ReactNode
  className?: string
}

export function SectionPanel({ title, description, action, children, className }: SectionPanelProps) {
  return (
    <section className={[
      'rounded-xl border border-[var(--border)] bg-[var(--surface)]',
      className ?? '',
    ].join(' ')}>
      <header className="flex flex-wrap items-center justify-between gap-3 border-b border-[var(--border)] px-4 py-4 md:px-6 md:py-5">
        <div>
          <h2 className="text-base font-semibold tracking-[-0.015em] text-[var(--text-primary)]">{title}</h2>
          {description ? <p className="mt-1.5 text-sm text-[var(--text-secondary)]">{description}</p> : null}
        </div>
        {action ? <div className="shrink-0">{action}</div> : null}
      </header>
      <div className="px-4 py-4 md:px-6 md:py-6">{children}</div>
    </section>
  )
}
