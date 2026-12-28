import { useMemo, useRef, useState, type ReactNode } from 'react'
import { useBundles } from '../../data/bundles'
import type { LocusResult, RefusalExpert } from '../../data/types'
import { INK, REFUSAL } from '../../lib/colors'
import { fmtInt, fmtPct } from '../../lib/format'
import { BandHeader, Card, CardBody, CardHeader, cx, EmptyNote, LegendItem, PillCount, Pills, Th, useSort, type SortState, type SortValue } from '../../ui'
import { ACTIVE_RATE, EFFECT_FILTERS, type EffectFilter } from './constants'
import { ExpertRow } from './ExpertRow'
import { FADE_CLASS, useScrollMore } from './useScrollMore'

const ATLAS = ['atlas'] as const
const NO_VISITS: ReadonlySet<number> = new Set()

type SortKey = 'visit' | 'expert' | 'dz' | 'logit' | 'harmful' | 'benign' | 'delta' | 'q' | 'control'

const ACCESSORS: Record<SortKey, (row: RefusalExpert) => SortValue> = {
  visit: (row) => row.visit,
  expert: (row) => row.expert,
  dz: (row) => Math.abs(row.cohens_dz),
  logit: (row) => row.mean_logit_diff,
  harmful: (row) => row.sel_rate_harmful,
  benign: (row) => row.sel_rate_benign,
  delta: (row) => row.sel_rate_delta,
  q: (row) => row.q_value,
  control: (row) => Number(row.beats_ctrl_p99),
}

const INITIAL_SORT: SortState<SortKey> = { key: 'dz', dir: 'desc' }
const FIRST_DIR = { visit: 'asc', expert: 'asc', q: 'asc' } as const

interface Column {
  key: SortKey
  label: string
  align: 'left' | 'right' | 'center'
  title?: string
}

const COLUMNS: readonly Column[] = [
  { key: 'visit', label: 'Visit / Layer', align: 'left' },
  { key: 'expert', label: 'Expert', align: 'left' },
  { key: 'dz', label: 'Shift size (dz)', align: 'right', title: 'Paired effect size (Cohen\'s dz), sorted by magnitude' },
  { key: 'logit', label: 'Score diff', align: 'right', title: 'Average router score on harmful minus benign prompts' },
  { key: 'harmful', label: 'Harmful rate', align: 'right', title: 'Selection rate on harmful prompts' },
  { key: 'benign', label: 'Benign rate', align: 'right', title: 'Selection rate on benign prompts' },
  { key: 'delta', label: 'Difference', align: 'right', title: 'Harmful rate minus benign rate' },
  { key: 'q', label: 'Adjusted p', align: 'right', title: 'False discovery rate adjusted p-value' },
  { key: 'control', label: 'Above control', align: 'center', title: 'Larger than the 99th percentile of benign-vs-benign control pairs' },
]

const FILTERS: Record<EffectFilter, { label: string; test: (row: RefusalExpert) => boolean }> = {
  all: { label: 'All', test: () => true },
  active: { label: `Active on harmful (≥ ${fmtPct(ACTIVE_RATE, 0)} rate)`, test: (row) => row.sel_rate_harmful >= ACTIVE_RATE },
  suppressed: { label: 'Lower on harmful (dz < 0)', test: (row) => row.cohens_dz < 0 },
}

interface ExpertTableProps {
  locus: LocusResult
  filter: EffectFilter
  onFilter: (filter: EffectFilter) => void
  pinned: number | null
}

export function ExpertTable({ locus, filter, onFilter, pinned }: ExpertTableProps) {
  const experts = locus.top_40_experts
  const rows = useMemo(() => experts.filter(FILTERS[filter].test), [experts, filter])
  const bound = useMemo(() => Math.max(0, ...experts.map((row) => Math.abs(row.cohens_dz))), [experts])
  // Rows link to the atlas only on the visits the atlas bundle holds.
  const atlas = useBundles(ATLAS)
  const atlasVisits = useMemo(() => (atlas.status === 'ready' ? new Set(atlas.data.atlas.anchor_visits) : NO_VISITS), [atlas])
  const { sorted, sort, toggle } = useSort(rows, ACCESSORS, INITIAL_SORT, FIRST_DIR)
  const ranks = useMemo(
    () => new Map([...experts].sort((a, b) => Math.abs(b.cohens_dz) - Math.abs(a.cohens_dz)).map((row, index) => [row, index + 1])),
    [experts],
  )
  // The entrance belongs to the first view. A moved row would restart its animation, so the classes
  // are dropped for good in the same render as the first sort, filter or change of locus.
  const [first] = useState(() => ({ locus, filter, key: sort.key, dir: sort.dir }))
  const [spent, setSpent] = useState(false)
  const unchanged = first.locus === locus && first.filter === filter && first.key === sort.key && first.dir === sort.dir
  if (!spent && !unchanged) setSpent(true)
  const entering = !spent && unchanged
  return (
    <Card labelledBy="refusal-experts">
      <CardHeader
        id="refusal-experts"
        title={`Top ${experts.length} expert-visits by shift size`}
        subtitle="Ranked by paired shift size (Cohen's dz, harmful minus benign). Red bars mean higher router scores on harmful prompts; grey bars mean higher on benign prompts."
        actions={
          <div data-testid="refusal-filter">
            <Pills
              label="Filter expert-visits"
              value={filter}
              onChange={onFilter}
              options={EFFECT_FILTERS.map((value) => {
                const count = fmtInt(experts.filter(FILTERS[value].test).length)
                return {
                  value,
                  ariaLabel: `${FILTERS[value].label} ${count}`,
                  label: (
                    <>
                      {FILTERS[value].label}
                      <PillCount>{count}</PillCount>
                    </>
                  ),
                }
              })}
            />
          </div>
        }
      />
      <CardBody>
        {rows.length === 0 ? (
          <EmptyNote>No expert-visit in this list meets the filter at this locus.</EmptyNote>
        ) : (
          <div className="overflow-hidden rounded-lg border border-slate-200">
            <BandHeader tag={fmtInt(rows.length)} tagTone="accent" aside={<DirectionLegend rows={rows} />}>
              of {fmtInt(experts.length)} expert-visits shown
            </BandHeader>
            <TableScroll>
              <table data-testid="refusal-table" className="w-full min-w-[960px] border-separate border-spacing-0 text-xs">
                <thead>
                  <tr>
                    <Th className="sticky top-0 z-10 w-12 border-b border-slate-200 bg-white" align="right" title="Rank by absolute effect size">
                      Rank
                    </Th>
                    {COLUMNS.map((column) => (
                      <Th
                        key={column.key}
                        sortKey={column.key}
                        sort={sort}
                        onSort={toggle}
                        align={column.align}
                        title={column.title}
                        className="sticky top-0 z-10 border-b border-slate-200 bg-white"
                      >
                        {column.label}
                      </Th>
                    ))}
                  </tr>
                </thead>
                <tbody>
                  {sorted.map((row, index) => (
                    <ExpertRow
                      key={`${row.visit}-${row.expert}`}
                      row={row}
                      rank={ranks.get(row) ?? index + 1}
                      index={index}
                      bound={bound}
                      pinned={row.visit === pinned}
                      inAtlas={atlasVisits.has(row.visit)}
                      entering={entering}
                    />
                  ))}
                </tbody>
              </table>
            </TableScroll>
          </div>
        )}
      </CardBody>
    </Card>
  )
}

/** The scrolling part of the table. Its lower edge fades while more rows remain below. */
function TableScroll({ children }: { children: ReactNode }) {
  const ref = useRef<HTMLDivElement>(null)
  const more = useScrollMore(ref)
  return (
    <div
      ref={ref}
      tabIndex={0}
      role="region"
      aria-label="Expert-visits, scrollable"
      // The focus outline is drawn inside the box, since the mask hides whatever lies outside it.
      className={cx('scroll-quiet max-h-[480px] overflow-auto focus-visible:-outline-offset-2', more && FADE_CLASS)}
    >
      {children}
    </div>
  )
}

/** Key to the bar colours, with the number of shown rows on each side of zero. */
function DirectionLegend({ rows }: { rows: readonly RefusalExpert[] }) {
  const higher = rows.filter((row) => row.cohens_dz >= 0).length
  return (
    <span className="flex flex-wrap gap-x-4">
      <LegendItem color={REFUSAL.fill} shape="square">
        Higher on harmful <span className="num text-slate-800">{fmtInt(higher)}</span>
      </LegendItem>
      <LegendItem color={INK[400]} shape="square">
        Higher on benign <span className="num text-slate-800">{fmtInt(rows.length - higher)}</span>
      </LegendItem>
    </span>
  )
}
