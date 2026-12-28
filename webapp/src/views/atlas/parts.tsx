import type { ReactNode } from 'react'
import { domainColor, scoreColor } from '../../lib/colors'
import { domainLabel, fmt, MISSING } from '../../lib/format'
import { cssVars } from '../../lib/motion'
import { cx, Panel } from '../../ui'

export const NO_NEURONS_NOTE = 'no scored neurons on this visit'

interface JevChipProps {
  score: number | null
  median: number
  digits: number
  className?: string
}

/** Explanation score on a value chip tinted with Neuronpedia's score scale. */
export function JevChip({ score, median, digits, className }: JevChipProps) {
  if (score === null) return <span className={cx('num text-slate-500', className)}>{MISSING}</span>
  return (
    <span
      className={cx('num inline-block rounded px-1.5 py-px text-mini font-bold text-slate-900 ring-1 ring-slate-200/70 ring-inset', className)}
      style={{ background: scoreColor(score, median) }}
    >
      {fmt(score, digits)}
    </span>
  )
}

/** Domain name with its identifying dot. */
export function DomainMark({ domain, className }: { domain: string; className?: string }) {
  return (
    <span className={cx('inline-flex items-center gap-1.5 whitespace-nowrap', className)}>
      <span aria-hidden className="size-1.5 shrink-0 rounded-full" style={{ background: domainColor(domain) }} />
      {domainLabel(domain)}
    </span>
  )
}

interface SlotPaneProps {
  label: string
  /** Definition shown behind the question mark. Left out where the pane already prints it. */
  help?: string
  /** Position in the first-view entrance of the pane. */
  order: number
  children: ReactNode
  bodyClassName?: string
}

/** One pane of the mixture of experts dashboard. */
export function SlotPane({ label, help, order, children, bodyClassName }: SlotPaneProps) {
  return (
    <section aria-label={label} className="rise-in" style={cssVars({ '--i': order })}>
      <Panel label={label} help={help} bodyClassName={bodyClassName}>
        {children}
      </Panel>
    </section>
  )
}

export function Muted({ children }: { children: ReactNode }) {
  return <p className="text-mini text-slate-500">{children}</p>
}

/** Definition of a measure, set under the values it explains. */
export function SlotNote({ children }: { children: ReactNode }) {
  return <p className="mt-2 text-mini text-pretty text-slate-500">{children}</p>
}
