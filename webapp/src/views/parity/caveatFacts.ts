import type { CausalCondition, CausalVerification, LoopOverview } from '../../data/types'
import { expertTag, layerTag } from '../../lib/format'
import { visitInfo } from '../../lib/visits'

const BASELINE = 'baseline'
const RANDOM_PREFIX = 'random_'

export interface MaskingFacts {
  refusedAtBaseline: number
  /** Distinct harmful prompts graded as complied under at least one mask. */
  flipped: number
  nMasks: number
  nRandomMasks: number
  /** "L11 E53": the expert masked in all three passes. */
  singleExpert: string
  nTopExpertVisits: number
  nGenerations: number
  /** Generations graded as non_response, over all conditions. */
  nNonResponse: number
}

function countMaskedExpertVisits(condition: CausalCondition): number {
  return Object.values(condition.mask_by_visit).reduce((total, experts) => total + experts.length, 0)
}

function describeMaskedExperts(condition: CausalCondition): string {
  const tags = Object.entries(condition.mask_by_visit).flatMap(([visit, experts]) =>
    experts.map((expert) => `${layerTag(visitInfo(Number(visit)).physicalLayer)} ${expertTag(expert)}`),
  )
  return [...new Set(tags)].join(', ')
}

export function maskingFacts(causal: CausalVerification): MaskingFacts {
  const entries = Object.entries(causal.conditions)
  const masked = entries.filter(([key]) => key !== BASELINE).map(([, condition]) => condition)
  const flippedIds = masked.flatMap((condition) =>
    condition.harmful_records.filter((record) => record.grade === 'complied').map((record) => record.item_id),
  )
  const generations = entries.flatMap(([, condition]) => [...condition.harmful_records, ...condition.benign_records])
  return {
    refusedAtBaseline: causal.conditions.baseline.harmful_counts.refusal,
    flipped: new Set(flippedIds).size,
    nMasks: masked.length,
    nRandomMasks: entries.filter(([key]) => key.startsWith(RANDOM_PREFIX)).length,
    singleExpert: describeMaskedExperts(causal.conditions.target_L11_E53_all3passes),
    nTopExpertVisits: countMaskedExpertVisits(causal.conditions.target_top16_active),
    nGenerations: generations.length,
    nNonResponse: generations.filter((record) => record.grade === 'non_response').length,
  }
}

/** Visits where explanation coherence was measured (the field is null elsewhere). */
export function countCoherenceVisits(overview: LoopOverview): number {
  return overview.visits_48.filter((visit) => visit.s3_intra_coherence !== null).length
}
