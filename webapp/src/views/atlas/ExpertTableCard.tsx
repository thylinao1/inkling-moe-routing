import { useMemo, useState } from 'react'
import { expertTag, fmtInt, MISSING } from '../../lib/format'
import { visitInfo } from '../../lib/visits'
import { Button, Card, CardHeader, CoordTag, EmptyNote, GuideBar, PillCount, Pills, SearchInput, type Option } from '../../ui'
import { ExpertTable } from './ExpertTable'
import { applyFilter, applySearch, FILTER_LABELS, FILTERS, type ExpertFilter, type ExpertRow, FILTER_NOTES } from './model'
import { Spotlights } from './Spotlights'
import type { AtlasState } from './state'
import { ScoreLegend } from '../../charts'
import { useEntrance } from './useEntrance'

function filterOptions(rows: readonly ExpertRow[], looped: boolean): Option<ExpertFilter>[] {
  return FILTERS.map((filter) => {
    const unavailable = filter === 'locked' && !looped
    const count = unavailable ? MISSING : fmtInt(applyFilter(rows, filter).length)
    return {
      value: filter,
      disabled: unavailable,
      title: unavailable ? 'This layer runs once, so it has no pass shares' : FILTER_NOTES[filter],
      ariaLabel: `${FILTER_LABELS[filter]} ${count}`,
      label: (
        <>
          {FILTER_LABELS[filter]}
          <PillCount>{count}</PillCount>
        </>
      ),
    }
  })
}

interface ExpertTableCardProps {
  rows: readonly ExpertRow[]
  medianScore: number
  state: AtlasState
}

/** Search, filters, spotlights and the table of the experts at one visit. */
export function ExpertTableCard({ rows, medianScore, state }: ExpertTableCardProps) {
  const { visit, expert, query } = state
  const looped = visitInfo(visit).isCore
  // Pass shares do not exist outside the loop. The URL keeps the filter for the next looped visit.
  const filter = state.filter === 'locked' && !looped ? 'all' : state.filter
  const options = useMemo(() => filterOptions(rows, looped), [rows, looped])
  const shown = useMemo(() => applySearch(applyFilter(rows, filter), query), [rows, filter, query])
  const maxRate = useMemo(() => Math.max(...rows.map((row) => row.data.activation_rate)), [rows])
  const searching = query.trim() !== ''
  const selectionHidden = !shown.some((row) => row.id === expert)
  // Rows arrive once, with the first list. A list changed by a visit, filter or search is at rest.
  const [entranceRef, entered] = useEntrance<HTMLDivElement>()
  const [firstShown] = useState(shown)

  return (
    <div ref={entranceRef}>
      <Card labelledBy="atlas-experts" className="overflow-hidden lg:flex lg:max-h-[calc(100dvh-var(--shell-top)-32px)] lg:flex-col">
        <CardHeader
          id="atlas-experts"
          title={
            <>
              Experts at <CoordTag visit={visit} />
            </>
          }
          subtitle="Click any row or Spotlight preset to inspect that expert on the right. Click column headers to sort."
        />
        <div className="space-y-3 px-5 pb-4">
          <GuideBar tone="guide" label="Column key">
            <strong className="font-medium text-slate-800">Topics used</strong> = effective topics out of 6 (1 = single topic, 6 = generalist).{' '}
            <strong className="font-medium text-slate-800">Pass share</strong> = split across Passes 1, 2, and 3.{' '}
            <strong className="font-medium text-slate-800">Explanation score</strong> = Neuronpedia explanation quality.{' '}
            <strong className="font-medium text-slate-800">Theme z</strong> = SDs above random neuron groups (&gt; +2 = clear theme; negative on universal hubs).
          </GuideBar>
          <div className="flex flex-wrap items-start gap-3 sm:flex-nowrap">
            <SearchInput
              value={query}
              onChange={state.setQuery}
              label="Search experts by number, topic, or neuron explanation"
              placeholder="Expert, topic, text"
              className="w-full shrink-0 sm:w-48"
            />
            <div data-testid="filter-pills" className="min-w-0 flex-1">
              <Pills label="Expert filter" size="sm" options={options} value={filter} onChange={state.setFilter} />
            </div>
          </div>
          <Spotlights visit={visit} expert={expert} onSelect={state.select} />
        </div>
        {shown.length > 0 ? (
          <ExpertTable
            rows={shown}
            visit={visit}
            expert={expert}
            maxRate={maxRate}
            medianScore={medianScore}
            entrance={!entered && shown === firstShown}
            onSelect={state.setExpert}
          />
        ) : (
          <div className="flex flex-col items-center gap-3 border-t border-slate-200 px-5 py-6">
            <EmptyNote className="w-full">
              {searching ? 'No expert at this visit matches this search and filter.' : 'No expert at this visit meets this filter.'}
            </EmptyNote>
            {searching ? (
              <Button onClick={() => state.setQuery('')}>Clear search</Button>
            ) : (
              <Button onClick={() => state.setFilter('all')}>Clear filter</Button>
            )}
          </div>
        )}
        <div className="flex flex-wrap items-center justify-between gap-x-6 gap-y-1 border-t border-slate-200 px-5 py-2">
          <p aria-live="polite" className="text-mini text-slate-500">
            <span className="num">{fmtInt(shown.length)}</span> of <span className="num">{fmtInt(rows.length)}</span> experts shown
            {selectionHidden ? (
              <>
                , <span className="num">{expertTag(expert)}</span> is outside this list
              </>
            ) : null}
          </p>
          <ScoreLegend median={medianScore} of="the median expert of this visit" />
        </div>
      </Card>
    </div>
  )
}
