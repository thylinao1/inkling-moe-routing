import type { ReactNode } from 'react'
import { cx } from './cx'

interface StatProps {
  /** What the number is, in sentence case. */
  label: ReactNode
  /** The number itself, already formatted. */
  value: ReactNode
  /** Unit or qualifier set beside the value. */
  unit?: ReactNode
  /** One short line of context under the value. */
  note?: ReactNode
  className?: string
  size?: 'md' | 'lg'
}

/** A labelled number. Values are set in mono with tabular figures. */
export function Stat({ label, value, unit, note, className, size = 'md' }: StatProps) {
  return (
    <div className={cx('min-w-0', className)}>
      <div className="text-mini font-medium text-slate-500">{label}</div>
      <div className="mt-0.5 flex items-baseline gap-1.5">
        <span className={cx('num font-semibold text-slate-900', size === 'lg' ? 'text-2xl tracking-[-0.03em]' : 'text-base tracking-[-0.02em]')}>
          {value}
        </span>
        {unit ? <span className="text-mini text-slate-500">{unit}</span> : null}
      </div>
      {note ? <div className="mt-0.5 text-mini text-slate-500">{note}</div> : null}
    </div>
  )
}

interface KeyValueProps {
  label: ReactNode
  children: ReactNode
  className?: string
}

/** One row of a definition list: label left, mono value right. */
export function KeyValue({ label, children, className }: KeyValueProps) {
  return (
    <div className={cx('flex items-baseline justify-between gap-4 py-1', className)}>
      <dt className="text-xs text-slate-500">{label}</dt>
      <dd className="num text-right text-xs text-slate-800">{children}</dd>
    </div>
  )
}
