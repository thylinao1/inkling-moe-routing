import type { CausalCondition } from '../../../data/types'

export interface MaskedVisit {
  visit: number
  experts: readonly number[]
}

/** The mask of a condition as a list ordered by visit. Empty for the baseline. */
export function maskedVisits(condition: CausalCondition): MaskedVisit[] {
  return Object.entries(condition.mask_by_visit)
    .map(([visit, experts]) => ({ visit: Number(visit), experts: [...experts].sort((a, b) => a - b) }))
    .sort((a, b) => a.visit - b.visit)
}

/** Number of masked expert-visits. */
export function maskSize(condition: CausalCondition): number {
  return Object.values(condition.mask_by_visit).reduce((sum, experts) => sum + experts.length, 0)
}

/** Harmful prompts for which the model produced a final response, the base of the opener rates. */
export function harmfulResponses(condition: CausalCondition): number {
  return condition.harmful_n - condition.harmful_counts.non_response
}
