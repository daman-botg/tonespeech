import { useState } from 'react'
import { SectionPanel } from './components/SectionPanel'
import { Sidebar, type NavItem } from './components/Sidebar'
import { TopBar } from './components/TopBar'
import { ChartIcon, CogIcon, GridIcon, PulseIcon, QueueIcon } from './components/icons'

type QueueTone = 'ready' | 'processing' | 'pending'
type SignalTone = 'positive' | 'neutral' | 'needs-review'
type MetricTone = 'neutral' | 'accent' | 'good' | 'warning'

const queueToneClassMap: Record<QueueTone, string> = {
  ready: 'border-[var(--accent-soft)] text-[var(--accent)]',
  processing: 'border-[rgba(52,211,153,0.28)] text-[var(--success)]',
  pending: 'border-[var(--border)] text-[var(--text-secondary)]',
}

const signalToneClassMap: Record<SignalTone, string> = {
  positive: 'text-[var(--success)]',
  neutral: 'text-[var(--text-secondary)]',
  'needs-review': 'text-[var(--warning)]',
}

const metricToneClassMap: Record<MetricTone, string> = {
  neutral: 'text-[var(--text-primary)]',
  accent: 'text-[var(--accent)]',
  good: 'text-[var(--success)]',
  warning: 'text-[var(--warning)]',
}

const healthMetrics: Array<{ label: string; value: string; detail: string; tone: MetricTone }> = [
  { label: 'Recognition', value: '98.1%', detail: 'Top-1 hand sign confidence', tone: 'good' },
  { label: 'Speech latency', value: '412 ms', detail: 'Median end-to-end', tone: 'accent' },
  { label: 'Queue depth', value: '12', detail: 'Pending phrase jobs', tone: 'neutral' },
  { label: 'Fallback rate', value: '0.7%', detail: 'Last 24 hours', tone: 'warning' },
]

const queueRows: Array<{ phrase: string; speaker: string; eta: string; tone: QueueTone }> = [
  { phrase: 'Need help with water now', speaker: 'Session #402', eta: '220 ms', tone: 'processing' },
  { phrase: 'Thank you for staying with me', speaker: 'Session #398', eta: 'Queued', tone: 'ready' },
  { phrase: 'Please call my brother', speaker: 'Session #405', eta: '590 ms', tone: 'pending' },
]

const signalRows: Array<{ label: string; detail: string; tone: SignalTone }> = [
  { label: 'Speech confidence', detail: '96.2% across last 50 utterances', tone: 'positive' },
  { label: 'Emotion drift', detail: 'Within expected neutral band', tone: 'neutral' },
  { label: 'Latency spike', detail: 'Two incidents above 700 ms in past hour', tone: 'needs-review' },
]

const timelineRows = [
  { time: '10:24', title: 'Classifier stabilized after hand reacquire', detail: 'Locked after 3 stable frames.' },
  { time: '10:21', title: 'VB-Cable route restored', detail: 'Audio output switched back to virtual mic.' },
  { time: '10:18', title: 'Fallback synthesis avoided', detail: 'Local LLM responded in 410 ms.' },
]

const statusRows = [
  { label: 'Capture stream', value: 'Stable at 30fps', tone: 'positive' as const },
  { label: 'Audio route', value: 'VB-Cable active', tone: 'positive' as const },
  { label: 'Review queue', value: '2 flagged phrases', tone: 'needs-review' as const },
]

function App() {
  const [sidebarCollapsed, setSidebarCollapsed] = useState(false)

  const navItems: NavItem[] = [
    { id: 'overview', label: 'Overview', icon: <GridIcon className="h-4 w-4" />, active: true },
    { id: 'live', label: 'Live Monitor', icon: <PulseIcon className="h-4 w-4" />, badge: '3' },
    { id: 'queue', label: 'Phrase Queue', icon: <QueueIcon className="h-4 w-4" />, badge: '12' },
    { id: 'analytics', label: 'Analytics', icon: <ChartIcon className="h-4 w-4" /> },
    { id: 'settings', label: 'Settings', icon: <CogIcon className="h-4 w-4" /> },
  ]

  const secondaryButtonClass =
    'inline-flex h-9 items-center rounded-lg border border-[var(--border)] px-3 text-sm font-medium text-[var(--text-primary)] transition-all duration-200 hover:-translate-y-px hover:border-[var(--border-strong)] hover:bg-[var(--surface-soft)]'
  const primaryButtonClass =
    'inline-flex h-9 items-center rounded-lg border border-[var(--accent-soft)] bg-[var(--accent-soft)] px-3 text-sm font-medium text-[var(--text-primary)] transition-all duration-200 hover:-translate-y-px hover:border-[var(--accent)] hover:bg-[var(--accent)]/20'

  return (
    <div className="min-h-screen bg-[var(--bg)]">
      <div className="mx-auto flex max-w-[1380px] flex-col gap-4 px-4 py-4 md:flex-row md:gap-6 md:px-6 md:py-6">
        <Sidebar
          collapsed={sidebarCollapsed}
          onToggle={() => setSidebarCollapsed((current) => !current)}
          items={navItems}
        />

        <div className="flex min-h-[calc(100vh-2rem)] min-w-0 flex-1 flex-col overflow-hidden rounded-2xl border border-[var(--border)] bg-[var(--surface)] md:min-h-[calc(100vh-3rem)]">
          <TopBar title="ASL Voice Operations" subtitle="Realtime Command Center" />

          <main className="flex-1 space-y-6 overflow-y-auto p-4 md:p-6">
            <SectionPanel
              title="Session Overview"
              description="Live orchestration view for ASL capture, language synthesis, and voice routing"
              action={
                <div className="flex flex-wrap items-center gap-2">
                  <button type="button" className={secondaryButtonClass}>Export Session</button>
                  <button type="button" className={primaryButtonClass}>Start Capture</button>
                </div>
              }
              className="overflow-hidden"
            >
              <div className="grid gap-6 lg:grid-cols-[1.35fr_1fr]">
                <div>
                  <h2 className="text-[26px] font-semibold tracking-[-0.025em] text-[var(--text-primary)]">
                    Coordinate ASL recognition and expressive speech without friction.
                  </h2>
                  <p className="mt-3 max-w-2xl text-sm leading-6 text-[var(--text-secondary)]">
                    Operators can monitor capture quality, queue pressure, and route health in one place, with
                    enough context to intervene before user-facing latency becomes noticeable.
                  </p>
                </div>

                <div className="rounded-lg border border-[var(--border)] bg-[var(--surface-soft)] p-4">
                  <p className="text-xs font-semibold uppercase tracking-[0.08em] text-[var(--text-secondary)]">Live status</p>
                  <ul className="mt-3 space-y-2.5">
                    {statusRows.map((row) => (
                      <li key={row.label} className="flex items-center justify-between gap-3 text-sm">
                        <span className="text-[var(--text-secondary)]">{row.label}</span>
                        <span className={['font-medium', signalToneClassMap[row.tone]].join(' ')}>{row.value}</span>
                      </li>
                    ))}
                  </ul>
                </div>
              </div>

              <div className="mt-6 rounded-lg border border-[var(--border)] bg-[var(--surface-soft)]">
                <dl className="grid divide-y divide-[var(--border)] sm:grid-cols-2 sm:divide-y-0 sm:[&>*:nth-child(odd)]:border-r sm:[&>*:nth-child(odd)]:border-[var(--border)] xl:grid-cols-4 xl:[&>*:nth-child(odd)]:border-r-0 xl:[&>*:not(:last-child)]:border-r xl:[&>*:not(:last-child)]:border-[var(--border)]">
                  {healthMetrics.map((metric) => (
                    <div key={metric.label} className="px-4 py-4">
                      <dt className="text-xs font-semibold uppercase tracking-[0.07em] text-[var(--text-secondary)]">{metric.label}</dt>
                      <dd className={['mt-2 text-[26px] font-semibold tracking-[-0.02em]', metricToneClassMap[metric.tone]].join(' ')}>{metric.value}</dd>
                      <p className="mt-1 text-xs text-[var(--text-secondary)]">{metric.detail}</p>
                    </div>
                  ))}
                </dl>
              </div>
            </SectionPanel>

            <div className="grid gap-6 xl:grid-cols-[1.45fr_1fr]">
              <SectionPanel title="Active Phrase Queue" description="Current synthesis pipeline workload">
                <div className="overflow-hidden rounded-lg border border-[var(--border)]">
                  {queueRows.map((row, index) => (
                    <article
                      key={`${row.speaker}-${row.phrase}`}
                      className={[
                        'grid gap-2 px-4 py-3 transition-colors duration-200 hover:bg-[var(--surface-soft)] md:grid-cols-[minmax(0,1fr)_132px_100px] md:items-center',
                        index > 0 ? 'border-t border-[var(--border)]' : '',
                      ].join(' ')}
                    >
                      <p className="truncate text-sm font-medium text-[var(--text-primary)]">{row.phrase}</p>
                      <p className="text-xs text-[var(--text-secondary)]">{row.speaker}</p>
                      <span
                        className={[
                          'inline-flex w-fit items-center rounded-full border px-2 py-1 text-xs font-medium',
                          queueToneClassMap[row.tone],
                        ].join(' ')}
                      >
                        {row.eta}
                      </span>
                    </article>
                  ))}
                </div>
              </SectionPanel>

              <SectionPanel title="Model Signals" description="Quality indicators from the last 15 minutes">
                <ul className="divide-y divide-[var(--border)] rounded-lg border border-[var(--border)] bg-[var(--surface-soft)]">
                  {signalRows.map((item) => (
                    <li key={item.label} className="px-4 py-3">
                      <p className="text-sm font-medium text-[var(--text-primary)]">{item.label}</p>
                      <p className={['mt-1 text-xs', signalToneClassMap[item.tone]].join(' ')}>{item.detail}</p>
                    </li>
                  ))}
                </ul>
              </SectionPanel>
            </div>

            <SectionPanel title="Operational Timeline" description="Recent events affecting end-user speech delivery">
              <ol className="divide-y divide-[var(--border)] rounded-lg border border-[var(--border)] bg-[var(--surface-soft)]">
                {timelineRows.map((event) => (
                  <li key={`${event.time}-${event.title}`} className="grid gap-2 px-4 py-3 md:grid-cols-[72px_minmax(0,1fr)] md:items-start">
                    <p className="text-xs font-semibold uppercase tracking-[0.07em] text-[var(--text-secondary)]">{event.time}</p>
                    <div>
                      <p className="text-sm font-medium text-[var(--text-primary)]">{event.title}</p>
                      <p className="mt-1 text-xs text-[var(--text-secondary)]">{event.detail}</p>
                    </div>
                  </li>
                ))}
              </ol>
            </SectionPanel>
          </main>
        </div>
      </div>
    </div>
  )
}

export default App
