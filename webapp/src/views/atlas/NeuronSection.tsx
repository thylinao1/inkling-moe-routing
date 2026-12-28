import { ArrowUpRight } from 'lucide-react'
import { useState } from 'react'
import type { AtlasNeuron } from '../../data/types'
import { fmt, neuronTag } from '../../lib/format'
import { BandHeader, cx, TintChip } from '../../ui'
import type { ExpertRow } from './model'
import { Muted, NO_NEURONS_NOTE, SlotNote, SlotPane } from './parts'

/** Longer explanations are cut to two lines. A few in the data run to thousands of characters. */
const LONG_TEXT = 110

function Description({ text }: { text: string }) {
  const [open, setOpen] = useState(false)
  if (text.length <= LONG_TEXT) return <span className="min-w-0 flex-1 wrap-anywhere text-slate-700">{text}</span>
  return (
    <span className="min-w-0 flex-1">
      <span
        tabIndex={open ? 0 : undefined}
        className={cx('wrap-anywhere text-slate-700', open ? 'scroll-quiet block max-h-40 overflow-y-auto' : 'line-clamp-2')}
      >
        {text}
      </span>
      <button type="button" aria-expanded={open} onClick={() => setOpen((value) => !value)} className="tx press rounded text-mini font-medium text-slate-500 hover:text-sky-700">
        {open ? 'Show less' : 'Show full text'}
      </button>
    </span>
  )
}

/** Same look as the shared ExternalLink, with the test hook that component does not accept. */
function NeuronLink({ expert, neuron }: { expert: number; neuron: AtlasNeuron }) {
  return (
    <a
      data-testid="neuron-link"
      href={neuron.url}
      target="_blank"
      rel="noopener noreferrer"
      className="tx num inline-flex w-28 shrink-0 items-center gap-0.5 text-mini whitespace-nowrap text-sky-700 underline-offset-2 hover:text-sky-800 hover:underline"
    >
      {neuronTag(expert, neuron.unit)}
      <ArrowUpRight aria-hidden className="size-3 shrink-0 opacity-70" />
      <span className="sr-only"> (opens in a new tab)</span>
    </a>
  )
}

interface NeuronGroupProps {
  label: string
  tag: string
  tone: 'positive' | 'negative'
  expert: number
  neurons: readonly AtlasNeuron[]
  medianScore: number
}

function NeuronGroup({ label, tag, tone, expert, neurons, medianScore }: NeuronGroupProps) {
  return (
    <div>
      <BandHeader tag={tag} tagTone={tone} aside="score">
        {label}
      </BandHeader>
      {neurons.length === 0 ? (
        <div className="px-3 py-1.5">
          <Muted>{NO_NEURONS_NOTE}</Muted>
        </div>
      ) : (
        <ul className="divide-y divide-slate-100">
          {neurons.map((neuron) => (
            <li key={neuron.flat_index} className="tx flex items-baseline gap-2 px-3 py-1.5 hover:bg-slate-50">
              <NeuronLink expert={expert} neuron={neuron} />
              <Description key={neuron.url} text={neuron.description} />
              <TintChip tone={neuron.jev_score >= medianScore ? 'positive' : 'negative'} className="shrink-0">
                {fmt(neuron.jev_score, 2)}
              </TintChip>
            </li>
          ))}
        </ul>
      )}
    </div>
  )
}

const HELP = 'Highest-scoring neurons inside this expert on Neuronpedia. POS = concepts that turn a neuron on; NEG = concepts that turn it off.'

interface NeuronSectionProps {
  row: ExpertRow
  medianScore: number
  selection: string
  order: number
}

export function NeuronSection({ row, medianScore, selection, order }: NeuronSectionProps) {
  return (
    <SlotPane label="Top neurons" help={HELP} order={order} bodyClassName={row.scored ? 'px-0! pb-1!' : undefined}>
      {row.scored ? (
        <div key={selection} className="atlas-swap">
          <NeuronGroup label="Positive explanations" tag="POS" tone="positive" expert={row.id} neurons={row.data.top_pos} medianScore={medianScore} />
          <NeuronGroup label="Negative explanations" tag="NEG" tone="negative" expert={row.id} neurons={row.data.top_neg} medianScore={medianScore} />
          <div className="px-3 pb-1.5">
            <SlotNote>POS = concepts that turn a neuron on; NEG = concepts that turn it off. Click any neuron ID to open it on Neuronpedia.</SlotNote>
          </div>
        </div>
      ) : (
        <Muted>{NO_NEURONS_NOTE}</Muted>
      )}
    </SlotPane>
  )
}
