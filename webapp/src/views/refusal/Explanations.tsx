import type { AtlasExpert, AtlasNeuron } from '../../data/types'
import { fmt } from '../../lib/format'
import { BandHeader, ExternalLink, TintChip } from '../../ui'

interface ExplanationsProps {
  expert: AtlasExpert | undefined
  medianScore: number
}

/** The explained neurons of one visit, in two lists headed like Neuronpedia's activation lists. */
export function Explanations({ expert, medianScore }: ExplanationsProps) {
  const positive = expert?.top_pos ?? []
  const negative = expert?.top_neg ?? []
  if (positive.length === 0 && negative.length === 0) {
    return <p className="px-3 pb-3 text-mini text-slate-500">No scored neurons on this visit.</p>
  }
  const medianNote = <>score, median {fmt(medianScore, 3)}</>
  return (
    <>
      {positive.length > 0 ? (
        <>
          <BandHeader tag="POS" tagTone="positive" aside={medianNote}>
            Positive explanations
          </BandHeader>
          <NeuronList neurons={positive} medianScore={medianScore} />
        </>
      ) : null}
      {negative.length > 0 ? (
        <>
          <BandHeader tag="NEG" tagTone="negative" aside={medianNote}>
            Negative explanations
          </BandHeader>
          <NeuronList neurons={negative} medianScore={medianScore} />
        </>
      ) : null}
    </>
  )
}

function NeuronList({ neurons, medianScore }: { neurons: readonly AtlasNeuron[]; medianScore: number }) {
  return (
    <ul className="py-1">
      {neurons.map((neuron) => (
        <li key={neuron.flat_index} className="tx grid grid-cols-[minmax(0,1fr)_auto_auto] items-baseline gap-2.5 px-3 py-1 hover:bg-sky-50">
          <span className="min-w-0">
            <ExternalLink href={neuron.url} className="text-xs">
              {neuron.description}
            </ExternalLink>
          </span>
          <span className="num text-micro text-slate-500">U{neuron.unit}</span>
          <TintChip
            tone={neuron.jev_score >= medianScore ? 'positive' : 'negative'}
            title={`Neuronpedia explanation quality score. The median expert of this visit scores ${fmt(medianScore, 3)}.`}
          >
            {fmt(neuron.jev_score, 3)}
          </TintChip>
        </li>
      ))}
    </ul>
  )
}
