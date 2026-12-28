import { ScoreLegend } from '../../../charts'
import type { Architecture } from '../../../data/types'
import { fmtInt } from '../../../lib/format'
import { BLOCK_POSITION_LABELS, CODA_START_VISIT, CORE_LAYERS, N_BLOCKS, N_PASSES, N_VISITS, PRELUDE_LAYERS, visitInfo } from '../../../lib/visits'
import { Card, CardBody, CardHeader, CoordTag, GuideBar } from '../../../ui'
import { ScoreChip, SameLayer } from '../SameLayer'
import { LoopPath, type LoopPathProps } from './LoopPath'

interface ReadoutProps {
  visit: number | null
  scores: readonly number[]
  scoreMedian: number
}

/** One line under the diagram: the marked visit, or what a column stands for. */
function Readout({ visit, scores, scoreMedian }: ReadoutProps) {
  if (visit === null) {
    return <p className="text-slate-500">Each column of the looped core is one physical layer. Its {N_PASSES} visits run the same weights.</p>
  }
  const info = visitInfo(visit)
  return (
    <>
      <CoordTag visit={visit} className="font-semibold" />
      <span className="text-slate-500">
        Block {info.unrolledBlock} of {N_BLOCKS}, {BLOCK_POSITION_LABELS[info.posInBlock].toLowerCase()}
      </span>
      <span className="inline-flex items-center gap-1.5 text-slate-500">
        Explanation score
        <ScoreChip score={scores[visit]} scoreMedian={scoreMedian} />
      </span>
      {info.isCore ? (
        <div className="flex items-center gap-3 sm:ml-auto">
          <span className="micro-label">Same weights</span>
          <SameLayer visit={visit} scores={scores} scoreMedian={scoreMedian} />
        </div>
      ) : null}
    </>
  )
}

interface LoopPathCardProps extends LoopPathProps {
  architecture: Architecture
}

export function LoopPathCard({ architecture, ...path }: LoopPathCardProps) {
  return (
    <Card labelledBy="loop-title">
      <CardHeader
        id="loop-title"
        title="How one token travels through the 48 visits"
        subtitle={`${fmtInt(architecture.num_physical_layers)} physical layers unroll into ${fmtInt(architecture.num_visits)} visits: ${PRELUDE_LAYERS} prelude layers, ${CORE_LAYERS} core layers repeated ${N_PASSES} times with shared weights, and ${N_VISITS - CODA_START_VISIT} coda layers.`}
        actions={<ScoreLegend median={path.scoreMedian} />}
      />
      <CardBody>
        <GuideBar tone="guide" label="How to read" className="mb-4">
          Each numbered cell is one visit (0 to 47), shaded by its average Neuronpedia neuron explanation score (green = higher, pink = lower). Hover or click any visit to inspect it and highlight it in the charts below.
        </GuideBar>
        <LoopPath {...path} />
        <div className="mt-3 flex min-h-10 flex-wrap items-center gap-x-6 gap-y-1.5 border-t border-slate-100 pt-3 text-xs">
          <Readout visit={path.hovered ?? path.pinned} scores={path.scores} scoreMedian={path.scoreMedian} />
        </div>
      </CardBody>
    </Card>
  )
}
