import { useMemo, useState } from 'react'
import type { AnyTrace, ExpertAtlas } from '../../data/types'
import { fmt, fmtFraction, layerTag } from '../../lib/format'
import { coreLayerIndex, coreLayerVisits, visitInfo } from '../../lib/visits'
import { BandHeader, CoordTag } from '../../ui'
import { atlasExperts, keptLinks, largestWeight, passMarks, visitColumn, type VisitColumn } from './columns'
import { ExpertRow } from './ExpertRow'
import { LinkGutter } from './LinkGutter'
import { Swapped } from './motion'
import { WeightNote } from './WeightNote'

/** Height of the band head of a pane. Matches h-8. */
const BAND_HEIGHT = 32
const PANE_BORDER = 1
/** First view: the passes fill in the order in which the model runs them. */
const PASS_DELAY = 110
const ROW_DELAY = 20
/** The curves to the next pass start once the bars before them are on their way. */
const LINK_DELAY = 260

const PASS_TAG: Record<0 | 1 | 2 | 3, string> = {
  0: 'bg-slate-300 text-slate-700',
  1: 'bg-sky-300 text-sky-950',
  2: 'bg-indigo-300 text-indigo-950',
  3: 'bg-amber-300 text-amber-950',
}

interface PassColumnProps {
  columns: readonly VisitColumn[]
  /** Position of this pass among the columns. */
  index: number
  /** Stored top-8 Jaccard with the previous pass. */
  jaccard: number | null
  swapId: string
  maxWeight: number | null
  atlas: ExpertAtlas | null
  highlighted: number | null
  onHighlight: (expert: number | null) => void
}

function PassColumn({ columns, index, jaccard, swapId, maxWeight, atlas, highlighted, onHighlight }: PassColumnProps) {
  const { visit, entropy, experts } = columns[index]
  const { passNum } = visitInfo(visit)
  const explanations = useMemo(() => atlasExperts(atlas, visit), [atlas, visit])
  const marks = useMemo(() => passMarks(columns, index), [columns, index])
  const kept = marks.filter((mark) => mark.kind === 'kept').length
  const throughout = marks.filter((mark) => mark.kind === 'first' && mark.passes.length === columns.length - 1).length
  return (
    <div data-testid="pass-column" className="min-w-0 overflow-hidden rounded-lg border border-slate-200 bg-white">
      <BandHeader
        className="h-8"
        tag={
          <span role="heading" aria-level={3}>
            Pass {passNum}
          </span>
        }
        tagClassName={PASS_TAG[passNum]}
        aside={
          <Swapped id={swapId} className="inline-block">
            Entropy <span className="font-bold text-slate-900">{fmt(entropy, 2)}</span>
          </Swapped>
        }
      >
        <Swapped id={visit} className="inline-block">
          <CoordTag visit={visit} />
        </Swapped>
      </BandHeader>
      <ul>
        {experts.map((item, rank) => (
          <ExpertRow
            // Keyed by rank: the row stays and its content changes, so the bar can move to the new weight.
            key={rank}
            item={item}
            visit={visit}
            swapId={swapId}
            maxWeight={maxWeight}
            mark={marks[rank]}
            explanations={explanations}
            highlighted={highlighted === item.expert}
            onHighlight={onHighlight}
            growDelay={index * PASS_DELAY + rank * ROW_DELAY}
          />
        ))}
      </ul>
      <p className="flex items-baseline justify-between gap-3 border-t border-slate-200 bg-slate-50 px-3 py-1.5 text-mini text-slate-500">
        {index > 0 ? (
          <>
            <span>
              Expert overlap with Pass {passNum - 1}{' '}
              <Swapped id={swapId} className="num ml-1 inline-block text-xs font-semibold text-slate-900">
                {fmt(jaccard, 2)}
              </Swapped>
            </span>
            <span>
              <Swapped id={swapId} className="num inline-block">
                {fmtFraction(kept, experts.length)}
              </Swapped>{' '}
              kept
            </span>
          </>
        ) : (
          <>
            <span>Chosen on all three passes</span>
            <Swapped id={swapId} className="num inline-block text-xs font-semibold text-slate-900">
              {fmtFraction(throughout, experts.length)}
            </Swapped>
          </>
        )}
      </p>
    </div>
  )
}

interface LoopColumnsProps {
  trace: AnyTrace
  token: number
  layer: number
  atlas: ExpertAtlas | null
  explained: readonly number[]
  /** True once the selection has changed after the columns were first seen. */
  settled: boolean
}

export function LoopColumns({ trace, token, layer, atlas, explained, settled }: LoopColumnsProps) {
  const swapId = `${trace.id}:${token}:${layer}`
  // The highlight belongs to one selection. After a change the same row holds another expert.
  const [highlight, setHighlight] = useState<{ id: string; expert: number | null }>({ id: swapId, expert: null })
  const highlighted = highlight.id === swapId ? highlight.expert : null
  const columns = useMemo(() => coreLayerVisits(layer).map((visit) => visitColumn(trace, visit, token)), [trace, token, layer])
  const [first, second, third] = columns
  const links = useMemo(() => [keptLinks(first, second), keptLinks(second, third)], [first, second, third])
  const maxWeight = largestWeight(columns)
  const index = coreLayerIndex(layer)
  const pane = {
    columns,
    swapId,
    maxWeight,
    atlas,
    highlighted,
    onHighlight: (expert: number | null) => setHighlight({ id: swapId, expert }),
  }
  const gutter = { id: swapId, highlighted, settled, rows: first.experts.length, top: PANE_BORDER + BAND_HEIGHT }
  return (
    <>
      <div className="mt-4 grid gap-y-4 lg:grid-cols-[minmax(0,1fr)_56px_minmax(0,1fr)_56px_minmax(0,1fr)]">
        <PassColumn index={0} jaccard={null} {...pane} />
        <LinkGutter links={links[0]} delay={LINK_DELAY} {...gutter} />
        <PassColumn index={1} jaccard={trace.core_jaccard_p1_p2[index][token]} {...pane} />
        <LinkGutter links={links[1]} delay={LINK_DELAY + PASS_DELAY} {...gutter} />
        <PassColumn index={2} jaccard={trace.core_jaccard_p2_p3[index][token]} {...pane} />
      </div>
      <div className="mt-3 space-y-0.5 text-mini text-slate-500">
        <WeightNote maxWeight={maxWeight} hasExplanations={explained.includes(layer)} />
        {atlas &&!explained.includes(layer) ? (
          <p>
            Neuronpedia explanations are available for layers <span className="num">{explained.map(layerTag).join(', ')}</span>.
          </p>
        ) : null}
      </div>
    </>
  )
}
