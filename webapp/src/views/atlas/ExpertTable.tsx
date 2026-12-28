import { useEffect, useRef, useState, type KeyboardEvent } from 'react'
import { Meter, PassShareBar } from '../../charts'
import { domainLabel, fmt, fmtPct, fmtSigned, MISSING } from '../../lib/format'
import { cssVars } from '../../lib/motion'
import { cx, ExpertTag, Th, useSort, type SortDir, type SortValue } from '../../ui'
import type { ExpertRow } from './model'
import { DomainMark, JevChip, NO_NEURONS_NOTE } from './parts'

type ColumnKey = 'expert' | 'rate' | 'domain' | 'effd' | 'pass' | 'jev' | 'z'

interface Column {
  key: ColumnKey
  label: string
  title: string
  align?: 'left' | 'right'
}

const COLUMNS: readonly Column[] = [
  { key: 'expert', label: 'Expert', title: 'Expert number' },
  { key: 'rate', label: 'Activation %', title: 'Share of tokens that select this expert, with a bar scaled to the top expert at this visit', align: 'right' },
  { key: 'domain', label: 'Top topic', title: 'Text topic most associated with this expert' },
  { key: 'effd', label: 'Topics used', title: 'Effective number of topics out of 6 (1 = single topic, 6 = generalist)', align: 'right' },
  { key: 'pass', label: 'Pass share', title: 'How activations split across Passes 1, 2, and 3, sorted by pass concentration' },
  { key: 'jev', label: 'Explanation score', title: 'Average Neuronpedia explanation quality score across positive neurons', align: 'right' },
  { key: 'z', label: 'Theme z', title: 'How tightly this expert\'s neurons share a theme vs. random groups, in SD', align: 'right' },
]

const ACCESSORS: Record<ColumnKey, (row: ExpertRow) => SortValue> = {
  expert: (row) => row.id,
  rate: (row) => row.data.activation_rate,
  domain: (row) => (row.domain === null ? null : domainLabel(row.domain)),
  effd: (row) => row.effectiveDomains,
  pass: (row) => row.data.pass_js_spec,
  jev: (row) => row.data.pos_jev_mean,
  z: (row) => row.z,
}

const FIRST_DIR: Partial<Record<ColumnKey, SortDir>> = { expert: 'asc', domain: 'asc', effd: 'asc' }
const CELL = 'h-8 border-b border-slate-100 px-2 py-0'
const RIGHT = 'num text-right text-slate-800'
/** Rows that arrive one after the other on first view: about what the pane shows. */
const ENTRANCE_ROWS = 14
const BAR_DELAY_MS = 30

function RowCells({ row, maxRate, medianScore, selected }: { row: ExpertRow; maxRate: number; medianScore: number; selected: boolean }) {
  const { data } = row
  return (
    <>
      <th scope="row" className={cx(CELL, 'relative pl-5 text-left font-medium')}>
        {selected ? <span aria-hidden className="absolute inset-y-0 left-0 w-0.5 bg-sky-600" /> : null}
        <ExpertTag expert={row.id} className={selected ? 'text-sky-700' : 'text-slate-900'} />
      </th>
      <td className={cx(CELL, RIGHT)}>
        <span className="inline-flex items-center gap-2.5">
          <Meter value={data.activation_rate} max={maxRate} height={4} track="bg-slate-200/70" className="w-14 shrink-0" />
          <span className="w-11 text-right">{fmtPct(data.activation_rate, 1)}</span>
        </span>
      </td>
      <td className={cx(CELL, 'text-slate-700')}>
        {row.domain === null ? <span className="num text-slate-500">{MISSING}</span> : <DomainMark domain={row.domain} />}
      </td>
      <td className={cx(CELL, RIGHT)}>{fmt(row.effectiveDomains, 2)}</td>
      <td className={CELL}>
        {data.pass_share ? <PassShareBar shares={data.pass_share} height={6} className="w-18" /> : <span className="text-mini text-slate-500">not looped</span>}
      </td>
      <td className={cx(CELL, 'text-right')}>
        <JevChip score={data.pos_jev_mean} median={medianScore} digits={3} />
      </td>
      <td className={cx(CELL, RIGHT, 'pr-5')} title={row.scored ? undefined : NO_NEURONS_NOTE}>
        {row.z === null ? <span className="text-slate-500">{MISSING}</span> : fmtSigned(row.z, 1)}
      </td>
    </>
  )
}

/** Enter and Space on a focused row select it, as a click does. Space must not scroll the pane. */
function selectOnKey(event: KeyboardEvent<HTMLTableRowElement>, id: number, onSelect: (expert: number) => void): void {
  if (event.key !== 'Enter' && event.key !== ' ') return
  event.preventDefault()
  onSelect(id)
}

interface ExpertTableProps {
  rows: readonly ExpertRow[]
  visit: number
  expert: number
  /** Largest activation rate at this visit, the full length of the activation bars. */
  maxRate: number
  medianScore: number
  /** True while this list is the first one and has not finished arriving. */
  entrance: boolean
  onSelect: (expert: number) => void
}

/** Sortable table of experts. Arrow keys move the selection through the current order. */
export function ExpertTable({ rows, visit, expert, maxRate, medianScore, entrance, onSelect }: ExpertTableProps) {
  const scrollRef = useRef<HTMLDivElement>(null)
  const { sorted, sort, toggle } = useSort<ExpertRow, ColumnKey>(rows, ACCESSORS, { key: 'rate', dir: 'desc' }, FIRST_DIR)
  // Sorting moves rows in the document, which would start their entrance again.
  const [firstSort] = useState(sort)
  const arriving = entrance && sort === firstSort
  const position = sorted.findIndex((row) => row.id === expert)
  const tabStop = position === -1 ? sorted[0]?.id : expert

  const rowElement = (id: number): HTMLTableRowElement | null =>
    scrollRef.current?.querySelector<HTMLTableRowElement>(`tr[data-expert="${id}"]`) ?? null

  // Bring a selection made elsewhere (link, spotlight, handoff) into view without moving the page.
  useEffect(() => {
    const pane = scrollRef.current
    const row = rowElement(expert)
    if (!pane || !row) return
    const paneBox = pane.getBoundingClientRect()
    const rowBox = row.getBoundingClientRect()
    const headerHeight = pane.querySelector('thead')?.getBoundingClientRect().height ?? 0
    if (rowBox.top >= paneBox.top + headerHeight && rowBox.bottom <= paneBox.bottom) return
    // Centre the row, then snap to whole rows so that none is cut by the sticky header.
    const target = pane.scrollTop + rowBox.top - paneBox.top - pane.clientHeight / 2
    pane.scrollTop = rowBox.height > 0 ? Math.round(target / rowBox.height) * rowBox.height : target
  }, [visit, expert])

  const onKeyDown = (event: KeyboardEvent<HTMLTableSectionElement>): void => {
    if (event.key !== 'ArrowDown' && event.key !== 'ArrowUp') return
    event.preventDefault()
    const step = event.key === 'ArrowDown' ? 1 : -1
    const target = position === -1 ? 0 : Math.min(sorted.length - 1, Math.max(0, position + step))
    const next = sorted[target]
    if (!next) return
    onSelect(next.id)
    const row = rowElement(next.id)
    row?.focus({ preventScroll: true })
    row?.scrollIntoView({ block: 'nearest' })
  }

  return (
    <div ref={scrollRef} data-entrance={arriving ? 'playing' : 'done'} className="atlas-table scroll-quiet max-h-[560px] scroll-pt-9 overflow-auto border-t border-slate-200">
      <table data-testid="expert-table" role="grid" aria-label={`Experts at visit ${visit}`} className="w-full min-w-[640px] border-separate border-spacing-0 text-xs">
        <thead>
          <tr>
            {COLUMNS.map((column, index) => (
              <Th
                key={column.key}
                sortKey={column.key}
                sort={sort}
                onSort={toggle}
                align={column.align}
                title={column.title}
                className={cx(
                  'sticky top-0 z-10 border-b border-slate-200 bg-slate-100 px-1!',
                  index === 0 && 'pl-4!',
                  index === COLUMNS.length - 1 && 'pr-4!',
                )}
              >
                {column.label}
              </Th>
            ))}
          </tr>
        </thead>
        <tbody onKeyDown={onKeyDown}>
          {sorted.map((row, index) => {
            const selected = row.id === expert
            return (
              <tr
                key={row.id}
                data-testid="expert-row"
                data-expert={row.id}
                aria-selected={selected}
                tabIndex={row.id === tabStop ? 0 : -1}
                onClick={() => onSelect(row.id)}
                onKeyDown={(event) => selectOnKey(event, row.id, onSelect)}
                style={arriving && index < ENTRANCE_ROWS ? cssVars({ '--i': index, '--grow-delay': `${index * BAR_DELAY_MS}ms` }) : undefined}
                className={cx(
                  'tx h-8 cursor-pointer focus-visible:-outline-offset-2',
                  selected ? 'bg-sky-50' : 'hover:bg-sky-50',
                  arriving && index < ENTRANCE_ROWS && 'rise-in',
                )}
              >
                <RowCells row={row} maxRate={maxRate} medianScore={medianScore} selected={selected} />
              </tr>
            )
          })}
        </tbody>
      </table>
    </div>
  )
}
