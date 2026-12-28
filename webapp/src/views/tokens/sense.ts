import type { PolysemyTrace } from '../../data/types'
import { jaccard, mean } from '../../lib/experts'
import { N_VISITS, STAGES, type StageSpan } from '../../lib/visits'

/**
 * Top-8 Jaccard between the two senses of one word, at the target token, for each of the
 * 48 visits. null where a trace does not hold the visit or the token.
 */
export function senseOverlap(first: PolysemyTrace, second: PolysemyTrace): (number | null)[] {
  return Array.from({ length: N_VISITS }, (_, visit) => {
    const a = first.expert_indices[visit]?.[first.target_token_pos]
    const b = second.expert_indices[visit]?.[second.target_token_pos]
    return a && b ? jaccard(a, b) : null
  })
}

export interface StageMean {
  span: StageSpan
  /** Mean over the visits of the stage, or null when none of them has a value. */
  value: number | null
}

/** Mean of a per-visit series over the prelude, each pass and the coda. */
export function stageMeans(perVisit: readonly (number | null)[]): StageMean[] {
  return STAGES.map((span) => {
    const values = perVisit.slice(span.start, span.end + 1).filter((value): value is number => value !== null)
    return { span, value: mean(values) }
  })
}
