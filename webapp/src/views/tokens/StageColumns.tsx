import { useMemo } from 'react'
import { Meter } from '../../charts'
import type { AnyTrace, ExpertAtlas } from '../../data/types'
import { INK } from '../../lib/colors'
import { fmt } from '../../lib/format'
import { cssVars } from '../../lib/motion'
import { BandHeader, CoordTag } from '../../ui'
import { largestWeight, visitColumn, type VisitColumn } from './columns'
import { AtlasTag, WEIGHT_DIGITS } from './ExpertRow'
import { Swapped } from './motion'
import { WeightNote } from './WeightNote'

/** First view: the visits fill in the order in which the model runs them. */
const VISIT_DELAY = 45
const ROW_DELAY = 15

interface StageColumnProps {
  column: VisitColumn
  /** Position among the visits on show. */
  index: number
  swapId: string
  maxWeight: number | null
  linked: boolean
}

function StageColumn({ column, index, swapId, maxWeight, linked }: StageColumnProps) {
  return (
    <div data-testid="stage-column" className="min-w-0 overflow-hidden rounded-lg border border-slate-200 bg-white">
      <BandHeader>
        <CoordTag visit={column.visit} />
      </BandHeader>
      <div className="flex items-baseline justify-between gap-2 border-b border-slate-200 bg-slate-50 px-3 py-1 text-mini text-slate-500">
        Entropy
        <Swapped id={swapId} className="num inline-block font-semibold text-slate-900">
          {fmt(column.entropy, 2)}
        </Swapped>
      </div>
      <ul>
        {column.experts.map(({ expert, weight }, rank) => (
          <li
            key={rank}
            style={cssVars({ '--grow-delay': `${index * VISIT_DELAY + rank * ROW_DELAY}ms` })}
            className="flex h-8 items-center gap-2 border-b border-slate-100 px-3 last:border-b-0"
          >
            <Swapped id={swapId} className="inline-block w-9 shrink-0">
              <AtlasTag expert={expert} visit={column.visit} linked={linked} />
            </Swapped>
            {weight !== null && maxWeight !== null ? (
              <>
                <Meter value={weight} max={maxWeight} color={INK[500]} className="min-w-0 flex-1" ariaLabel={`Routing weight ${fmt(weight, WEIGHT_DIGITS)}`} />
                <Swapped id={swapId} className="num inline-block w-7 shrink-0 text-right text-mini font-medium text-slate-700">
                  {fmt(weight, WEIGHT_DIGITS)}
                </Swapped>
              </>
            ) : null}
          </li>
        ))}
      </ul>
    </div>
  )
}

interface StageColumnsProps {
  trace: AnyTrace
  token: number
  visits: readonly number[]
  atlas: ExpertAtlas | null
}

/** The six prelude or coda visits. They run different layers, so nothing is compared between them. */
export function StageColumns({ trace, token, visits, atlas }: StageColumnsProps) {
  const columns = useMemo(() => visits.map((visit) => visitColumn(trace, visit, token)), [trace, token, visits])
  const maxWeight = largestWeight(columns)
  return (
    <>
      <div className="grid grid-cols-2 gap-3 sm:grid-cols-3 lg:grid-cols-6">
        {columns.map((column, index) => (
          <StageColumn
            key={column.visit}
            column={column}
            index={index}
            swapId={`${trace.id}:${token}`}
            maxWeight={maxWeight}
            linked={atlas?.anchor_visits.includes(column.visit) ?? false}
          />
        ))}
      </div>
      <div className="mt-3 space-y-0.5 text-mini text-slate-500">
        <p>These visits run six different layers, so their expert ids are unrelated.</p>
        <WeightNote maxWeight={maxWeight} hasExplanations={false} />
      </div>
    </>
  )
}
