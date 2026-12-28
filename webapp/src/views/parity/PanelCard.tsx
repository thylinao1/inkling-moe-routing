import { useId, type ReactNode } from 'react'
import { BandHeader, cx } from '../../ui'

interface PanelCardProps {
  testId: string
  title: string
  subtitle?: ReactNode
  /** Exposed as data-state, for cards that switch between queued and ready. */
  state?: 'queued' | 'ready'
  /** A heavier head, for the one block a reader should not pass over. */
  statement?: boolean
  children: ReactNode
}

/**
 * One block of the panel in the finish of a dashboard pane: 8px corners, a hairline and the low
 * shadow. It carries the test hook, and its parts run edge to edge so that list bands can head them.
 */
export function PanelCard({ testId, title, subtitle, state, statement = false, children }: PanelCardProps) {
  const id = useId()
  return (
    <section
      data-testid={testId}
      data-state={state}
      aria-labelledby={id}
      className={cx('rounded-lg border border-slate-200 bg-white shadow-panel', statement && 'border-t-[3px] border-t-slate-900')}
    >
      <header className="px-3 pt-3 pb-2.5">
        <h2 id={id} className={cx('leading-6 tracking-[-0.017em]', statement ? 'text-[17px] font-bold text-slate-900' : 'text-[15px] font-semibold text-slate-800')}>
          {title}
        </h2>
        {subtitle ? <p className="mt-0.5 text-xs text-slate-500">{subtitle}</p> : null}
      </header>
      {children}
    </section>
  )
}

export function PanelBody({ children, className }: { children: ReactNode; className?: string }) {
  return <div className={cx('px-3 pb-3', className)}>{children}</div>
}

interface BandProps {
  title: string
  /** Value at the right end of the band. */
  aside?: ReactNode
  children: ReactNode
}

/** A part of a pane under the slate list band of the dashboard. */
export function Band({ title, aside, children }: BandProps) {
  return (
    <div>
      <BandHeader aside={aside}>
        <span role="heading" aria-level={3}>
          {title}
        </span>
      </BandHeader>
      <div className="px-3 py-3">{children}</div>
    </div>
  )
}

/** A label inside a band: small, bold capitals. */
export function SubLabel({ children }: { children: ReactNode }) {
  return <h4 className="text-mini font-bold tracking-[0.02em] text-slate-500 uppercase">{children}</h4>
}

/** The foot of a pane, for detail that opens on demand. */
export function PaneFoot({ children }: { children: ReactNode }) {
  return <div className="border-t border-slate-100 px-3 py-1.5">{children}</div>
}
