import { useMemo } from 'react'
import type { AtlasVisit, ExpertAtlas, LoopOverview } from '../../data/types'
import { expertTag } from '../../lib/format'
import { lastInputWasKeyboard } from '../../lib/motion'
import { visitInfo } from '../../lib/visits'
import { ExternalLink } from '../../ui'
import { CoherenceSection } from './CoherenceSection'
import { DriftSection, HandoffSection } from './CrossPassSections'
import { DomainPane } from './DomainPane'
import type { ExpertRow } from './model'
import { NeuronSection } from './NeuronSection'
import { PassPane } from './PassPane'
import { SlotSelectors } from './SlotSelectors'
import { SummaryPane } from './SummaryPane'
import { useEntrance } from './useEntrance'

const SLOT_CAPTION = 'NEURONPEDIA PROTOTYPE · MIXTURE OF EXPERTS'

interface MoeSlotProps {
  atlas: ExpertAtlas
  overview: LoopOverview
  anchors: ReadonlySet<number>
  visit: number
  record: AtlasVisit
  rows: readonly ExpertRow[]
  row: ExpertRow
  /** Median explanation score of the experts at this visit. */
  medianScore: number
  onVisit: (visit: number) => void
  onExpert: (expert: number) => void
}

/** Pane in the style of the Neuronpedia feature dashboard, showing one expert at one visit. */
export function MoeSlot({ atlas, overview, anchors, visit, record, rows, row, medianScore, onVisit, onExpert }: MoeSlotProps) {
  const [entranceRef, entered] = useEntrance<HTMLElement>()
  const selection = `${visit}-${row.id}`
  // Decided when the selection changes and kept until it changes again.
  // eslint-disable-next-line react-hooks/exhaustive-deps
  const instant = useMemo(() => lastInputWasKeyboard(), [selection])
  const { physicalLayer } = visitInfo(visit)
  const layer = overview.core_layers_12.find((entry) => entry.physical_layer === physicalLayer)
  const drift = Object.entries(atlas.pass_semantic_drift).find(([key]) => Number(key) === physicalLayer)?.[1]
  const firstNeuron = row.data.top_pos[0] ?? row.data.top_neg[0]
  return (
    <section
      ref={entranceRef}
      data-testid="moe-slot"
      data-entrance={entered ? 'done' : 'playing'}
      data-instant={instant}
      aria-label={`Mixture of experts pane for ${expertTag(row.id)}`}
      className="atlas-slot"
    >
      <p className="num mb-0.5 text-micro text-slate-500">{SLOT_CAPTION}</p>
      <p className="mb-2 text-mini text-slate-500">
        Preview of a drop-in Mixture-of-Experts panel for Neuronpedia: firing rate, pass split, topic affinity, theme coherence, and direct links to top neurons.
      </p>
      <div className="space-y-2 rounded-lg border border-slate-200 bg-white p-2 text-xs shadow-panel">
        <SlotSelectors row={row} rows={rows} visit={visit} anchors={anchors} onVisit={onVisit} onExpert={onExpert} />
        <SummaryPane row={row} rows={rows} selection={selection} medianScore={medianScore} topK={overview.architecture.top_k} order={0} />
        <PassPane atlas={atlas} row={row} visit={visit} selection={selection} order={1} />
        <DomainPane row={row} domains={atlas.domains} selection={selection} order={2} />
        <CoherenceSection row={row} rows={rows} record={record} unitsPerExpert={overview.architecture.intermediate_size} selection={selection} order={3} />
        {layer ? <HandoffSection layer={layer} expert={row.id} onSelect={onExpert} selection={selection} order={4} /> : null}
        {drift ? <DriftSection drift={drift} expert={row.id} selection={selection} order={5} /> : null}
        <NeuronSection row={row} medianScore={medianScore} selection={selection} order={6} />
        {firstNeuron ? (
          <div className="flex justify-end">
            <ExternalLink href={firstNeuron.url} className="rounded px-2 py-1 text-mini font-medium tracking-[0.02em] uppercase hover:bg-sky-100 hover:no-underline!">
              Open on Neuronpedia
            </ExternalLink>
          </div>
        ) : null}
      </div>
    </section>
  )
}
