import type { ReactNode } from 'react'
import { cx } from './cx'

/** One bordered strip of divided cells. The 1px gaps show the slate behind the white cells. */
export function StatStrip({ children, className }: { children: ReactNode; className?: string }) {
  return (
    <div className={cx('grid gap-px overflow-hidden rounded-md border border-slate-200 bg-slate-200', className)}>{children}</div>
  )
}

export function StatCell({ children, className }: { children: ReactNode; className?: string }) {
  return <div className={cx('min-w-0 bg-white px-3 py-2.5', className)}>{children}</div>
}

/** Label with room for two lines, so the values of a strip share one baseline. */
export function StatLabel({ children }: { children: ReactNode }) {
  return <span className="block min-h-8">{children}</span>
}
