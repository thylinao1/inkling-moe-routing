import { RotateCw, TriangleAlert } from 'lucide-react'
import type { ReactNode } from 'react'
import { BundleError } from '../data/bundles'
import { Card } from './Card'
import { Button } from './controls'
import { cx } from './cx'

/** Placeholder block shown while data loads. */
export function Skeleton({ className }: { className?: string }) {
  return <div aria-hidden className={cx('animate-pulse rounded-md bg-slate-200/70', className)} />
}

/** Page-level placeholder with the rough shape of a view: a title, a strip and two panels. */
export function ViewSkeleton() {
  return (
    <div role="status" aria-label="Loading data" className="space-y-5">
      <div className="space-y-2.5 border-b border-slate-200 pb-5">
        <Skeleton className="h-7 w-80" />
        <Skeleton className="h-4 w-[36rem] max-w-full" />
      </div>
      <Skeleton className="h-24 w-full rounded-xl bg-white ring-1 ring-slate-200" />
      <Skeleton className="h-96 w-full rounded-xl bg-white ring-1 ring-slate-200" />
      <div className="grid gap-5 lg:grid-cols-2">
        <Skeleton className="h-64 rounded-xl bg-white ring-1 ring-slate-200" />
        <Skeleton className="h-64 rounded-xl bg-white ring-1 ring-slate-200" />
      </div>
    </div>
  )
}

interface LoadErrorProps {
  error: Error
  onRetry: () => void
}

/** Shown when a data bundle cannot be loaded. Says what failed and offers a retry. */
export function LoadError({ error, onRetry }: LoadErrorProps) {
  const file = error instanceof BundleError ? error.file : null
  return (
    <Card as="div" className="mx-auto max-w-xl px-5 py-5">
      <div role="alert" className="flex gap-3">
        <TriangleAlert aria-hidden className="mt-0.5 size-4 shrink-0 text-amber-600" />
        <div className="min-w-0">
          <p className="text-sm font-semibold text-slate-900">Data could not be loaded</p>
          <p className="mt-1 text-xs text-slate-600">{error.message}</p>
          {file ? <p className="num mt-2 text-mini text-slate-500">public/data/{file}</p> : null}
          <Button onClick={onRetry} className="mt-3">
            <RotateCw aria-hidden className="size-3.5" />
            Load again
          </Button>
        </div>
      </div>
    </Card>
  )
}

interface BundleGateState {
  status: 'loading' | 'error' | 'ready'
  error: Error | null
  retry: () => void
}

/** Renders the loading or error state of `useBundles`. Returns null once the data is ready. */
export function BundleStatus({ state, skeleton }: { state: BundleGateState; skeleton?: ReactNode }) {
  if (state.status === 'loading') return <>{skeleton ?? <ViewSkeleton />}</>
  if (state.status === 'error' && state.error) return <LoadError error={state.error} onRetry={state.retry} />
  return null
}

/** Quiet message for a pane that has nothing to show for the current selection. */
export function EmptyNote({ children, className }: { children: ReactNode; className?: string }) {
  return (
    <p className={cx('rounded-md border border-dashed border-slate-200 px-3 py-6 text-center text-xs text-slate-500', className)}>
      {children}
    </p>
  )
}
