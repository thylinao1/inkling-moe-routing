import { fmt } from '../../lib/format'
import { WEIGHT_DIGITS } from './ExpertRow'

interface WeightNoteProps {
  /** Largest weight on show, or null when the prompt has no stored weights. */
  maxWeight: number | null
  /** True when the rows on show carry explanation text. */
  hasExplanations: boolean
}

/** Says how rows are ordered and scaled, or why a trace has no bars. */
export function WeightNote({ maxWeight, hasExplanations }: WeightNoteProps) {
  if (maxWeight === null) return <p>No weights are stored for this prompt, so experts are listed by index.</p>
  return (
    <p>
      Rows are ordered by routing weight (the 8 chosen weights sum to 8.0), and bars run from 0 to the largest weight shown (
      <span className="num">{fmt(maxWeight, WEIGHT_DIGITS)}</span>).
      {hasExplanations ? ' Click any expert tag to open its full 1,152-neuron profile in Expert Atlas, or click a neuron description to open it on Neuronpedia.' : null}
    </p>
  )
}
