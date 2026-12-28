import { ArrowDown, ArrowUp, ChevronsUpDown } from 'lucide-react'
import { useMemo, useState, type ReactNode } from 'react'
import { cx } from './cx'

export type SortDir = 'asc' | 'desc'

export interface SortState<K extends string> {
  key: K
  dir: SortDir
}

/** Value used to order a row. null and undefined always sort last. */
export type SortValue = number | string | null | undefined

function compare(a: SortValue, b: SortValue, dir: SortDir): number {
  const aMissing = a === null || a === undefined || (typeof a === 'number' && Number.isNaN(a))
  const bMissing = b === null || b === undefined || (typeof b === 'number' && Number.isNaN(b))
  if (aMissing || bMissing) return aMissing === bMissing ? 0 : aMissing ? 1 : -1
  const order = typeof a === 'number' && typeof b === 'number' ? a - b : String(a).localeCompare(String(b))
  return dir === 'asc' ? order : -order
}

/**
 * Sorting for a table. `accessors` maps each sortable column key to the value it sorts by.
 * Clicking the active column flips the direction. A new column starts in `firstDir`.
 */
export function useSort<T, K extends string>(
  rows: readonly T[],
  accessors: Record<K, (row: T) => SortValue>,
  initial: SortState<K>,
  firstDir: Partial<Record<K, SortDir>> = {},
): { sorted: T[]; sort: SortState<K>; toggle: (key: K) => void } {
  const [sort, setSort] = useState<SortState<K>>(initial)
  const sorted = useMemo(() => {
    const read = accessors[sort.key]
    return [...rows].sort((a, b) => compare(read(a), read(b), sort.dir))
    // Accessors are expected to be a stable module-level object.
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [rows, sort])
  const toggle = (key: K): void =>
    setSort((current) =>
      current.key === key
        ? { key, dir: current.dir === 'asc' ? 'desc' : 'asc' }
        : { key, dir: firstDir[key] ?? 'desc' },
    )
  return { sorted, sort, toggle }
}

interface ThProps<K extends string> {
  children: ReactNode
  /** Makes the column sortable. */
  sortKey?: K
  sort?: SortState<K>
  onSort?: (key: K) => void
  align?: 'left' | 'right' | 'center'
  className?: string
  title?: string
}

/** Table header cell. Sortable columns render a button and expose aria-sort. */
export function Th<K extends string>({ children, sortKey, sort, onSort, align = 'left', className, title }: ThProps<K>) {
  const active = sortKey !== undefined && sort?.key === sortKey
  const alignClass = align === 'right' ? 'text-right' : align === 'center' ? 'text-center' : 'text-left'
  const base = 'text-mini font-medium whitespace-nowrap text-slate-500'
  if (sortKey === undefined || !onSort) {
    return (
      <th scope="col" title={title} className={cx('px-2 py-2', base, alignClass, className)}>
        {children}
      </th>
    )
  }
  const Icon = !active ? ChevronsUpDown : sort?.dir === 'asc' ? ArrowUp : ArrowDown
  return (
    <th
      scope="col"
      aria-sort={active ? (sort?.dir === 'asc' ? 'ascending' : 'descending') : 'none'}
      className={cx('px-2 py-1', alignClass, className)}
    >
      <button
        type="button"
        title={title}
        onClick={() => onSort(sortKey)}
        className={cx(
          'tx inline-flex items-center gap-1 rounded px-1 py-1 hover:bg-sky-100 hover:text-sky-700',
          base,
          align === 'right' && 'flex-row-reverse',
          active && 'text-slate-900',
        )}
      >
        {children}
        <Icon aria-hidden className={cx('size-3 shrink-0', active ? 'text-sky-600' : 'text-slate-300')} />
      </button>
    </th>
  )
}
