// Data for the inspector columns: the eight experts of one token at one visit.

import type { AnyTrace, AtlasExpert, ExpertAtlas } from '../../data/types'
import { rankExperts, type RankedExpert } from '../../lib/experts'
import { CORE_LAYER_LIST, coreLayerVisits, visitInfo } from '../../lib/visits'
import { isCorpus } from './model'

export interface VisitColumn {
  visit: number
  entropy: number
  experts: readonly RankedExpert[]
}

export interface KeptLink {
  expert: number
  /** Row of the expert in the left column and in the right column. */
  from: number
  to: number
}

export function visitColumn(trace: AnyTrace, visit: number, token: number): VisitColumn {
  const weights = isCorpus(trace) ? trace.expert_weights[visit][token] : null
  const ranked = rankExperts(trace.expert_indices[visit][token], weights)
  return {
    visit,
    entropy: trace.entropy_sigmoid[visit][token],
    // Without weights the stored order is not a ranking, so the rows are listed by expert index.
    experts: weights ? ranked : [...ranked].sort((a, b) => a.expert - b.expert),
  }
}

/** Experts present in both columns, with their row in each. */
export function keptLinks(left: VisitColumn, right: VisitColumn): KeptLink[] {
  return left.experts.flatMap(({ expert }, from) => {
    const to = right.experts.findIndex((other) => other.expert === expert)
    return to === -1 ? [] : [{ expert, from, to }]
  })
}

/** How the choice of one expert on one pass relates to the other passes. */
export type PassMark =
  /** On the first pass: the later passes that choose the expert too. */
  | { kind: 'first'; passes: readonly number[] }
  /** On a later pass: whether the pass before also chose the expert. */
  | { kind: 'kept' }
  | { kind: 'new' }

/** One mark per expert of the column at `index`, in row order. */
export function passMarks(columns: readonly VisitColumn[], index: number): PassMark[] {
  const has = (column: VisitColumn, expert: number): boolean => column.experts.some((item) => item.expert === expert)
  return columns[index].experts.map(({ expert }): PassMark => {
    if (index > 0) return { kind: has(columns[index - 1], expert) ? 'kept' : 'new' }
    const passes = columns.slice(1).filter((column) => has(column, expert))
    return { kind: 'first', passes: passes.map((column) => visitInfo(column.visit).passNum) }
  })
}

/** Largest routing weight across columns, or null when the trace has no weights. */
export function largestWeight(columns: readonly VisitColumn[]): number | null {
  const weights = columns.flatMap((column) => column.experts.map((item) => item.weight)).filter((weight) => weight !== null)
  return weights.length === 0 ? null : Math.max(...weights)
}

/** Atlas entries by expert id, or null when the visit has no S3 explanations. */
export function atlasExperts(atlas: ExpertAtlas | null, visit: number): ReadonlyMap<number, AtlasExpert> | null {
  if (!atlas?.anchor_visits.includes(visit)) return null
  const entry: ExpertAtlas['visits'][string] | undefined = atlas.visits[String(visit)]
  return entry ? new Map(entry.experts.map((expert) => [expert.expert, expert])) : null
}

/** Looped layers whose three visits all have S3 explanations. */
export function explainedLayers(atlas: ExpertAtlas | null): number[] {
  if (!atlas) return []
  const anchors = new Set(atlas.anchor_visits)
  return CORE_LAYER_LIST.filter((layer) => coreLayerVisits(layer).every((visit) => anchors.has(visit)))
}
