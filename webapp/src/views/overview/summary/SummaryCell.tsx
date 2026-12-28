import type { ReactNode } from 'react'
import { Button, Skeleton } from '../../../ui'

const LABEL_CLASS = 'micro-label whitespace-nowrap'

/** Size of the micro-visual at the right of each cell. */
export const MICRO = { width: 96, height: 48 } as const

interface SummaryCellProps {
  label: ReactNode
  value: ReactNode
  /** Micro-visual at the right of the value. Leave out when the value needs the full width. */
  visual?: ReactNode
  /** A mark across the full width, directly under the value. */
  axis?: ReactNode
  /** Context lines under the value. */
  children: ReactNode
}

/** One pane of the summary strip: label and value left, micro-visual right, context under a hairline. */
export function SummaryCell({ label, value, visual, axis, children }: SummaryCellProps) {
  return (
    <>
      <h2 className={LABEL_CLASS}>{label}</h2>
      <div className="@container mt-1.5 flex min-h-13 items-center justify-between gap-3">
        <div className="min-w-0 flex-1">
          <div className="num text-2xl font-semibold tracking-[-0.03em] whitespace-nowrap text-slate-900 @max-[224px]:text-xl">{value}</div>
          {axis}
        </div>
        {visual === undefined ? null : (
          <div className="shrink-0" style={{ width: MICRO.width, height: MICRO.height }}>
            {visual}
          </div>
        )}
      </div>
      <div className="mt-2.5 space-y-1 border-t border-slate-100 pt-2.5 text-mini text-slate-500">{children}</div>
    </>
  )
}

/** A cell whose bundle is still loading or could not be loaded. */
export function PendingCell({ label, error, onRetry }: { label: string; error: Error | null; onRetry: () => void }) {
  if (error) {
    return (
      <div role="alert">
        <h2 className={LABEL_CLASS}>{label}</h2>
        <p className="mt-1 mb-2 text-mini text-slate-600">{error.message}</p>
        <Button onClick={onRetry}>Load again</Button>
      </div>
    )
  }
  return (
    <div role="status" aria-label={`Loading ${label}`}>
      <h2 className={LABEL_CLASS}>{label}</h2>
      <div className="mt-1.5 flex min-h-13 items-center justify-between gap-3">
        <Skeleton className="h-6 w-24" />
        <Skeleton className="h-12 w-24" />
      </div>
      <Skeleton className="mt-5 h-3 w-full" />
      <Skeleton className="mt-2 h-3 w-3/4" />
    </div>
  )
}

/** Plain sky link at the end of a cell. */
export function CellLink({ href, children }: { href: string; children: ReactNode }) {
  return (
    <a href={href} className="tx font-medium text-sky-700 underline-offset-2 hover:text-sky-800 hover:underline">
      {children}
    </a>
  )
}
