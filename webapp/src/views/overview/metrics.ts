import type { BlockPosProfile, VisitRecord } from '../../data/types'
import { mean } from '../../lib/experts'
import { ALL_VISITS, visitInfo } from '../../lib/visits'

export const METRIC_IDS = ['entropy', 'margin', 'effexp', 'vocab', 'effd'] as const
export type MetricId = (typeof METRIC_IDS)[number]

export const SCOPES = ['all48', 'core36'] as const
export type Scope = (typeof SCOPES)[number]

export const SCOPE_VISITS: Record<Scope, number> = { all48: 48, core36: 36 }

/** Visit fields that are plotted and that also have a correlation with the explanation score. */
export type MetricField =
  | 'entropy_sigmoid_mean'
  | 'top8_vs_top9_margin_mean'
  | 'marginal_effective_experts'
  | 'vocab_spec_input_top8'
  | 'vocab_spec_next_top8'
  | 'mean_effective_domains'

type CiField = 'entropy_sigmoid_ci95' | 'top8_vs_top9_margin_ci95'
type BlockField = Exclude<keyof BlockPosProfile, 'all48_jev_mean' | 'core36_jev_mean' | 'core36_domain_npmi'>

export interface MetricLine {
  field: MetricField
  /** Legend name. */
  label: string
  /** Shorter name for the narrow hover cards. */
  compact: string
  /** One word that tells two lines of the same metric apart. */
  short: string
  ciField?: CiField
  /** Block profile exported by the bundle. Without it the profile is computed from the visits. */
  blockField?: BlockField
  dashed?: boolean
}

export interface MetricSpec {
  id: MetricId
  pill: string
  /** Plain-English summary of what the metric measures and what higher vs. lower means. */
  meaning: string
  /** Plain-English takeaway of what stands out across the 48 visits. */
  takeaway: string
  /** Plain-English takeaway for the 6-layer block position chart. */
  blockTakeaway: string
  /** Decimals for a single value. */
  digits: number
  /** Decimals for the tick labels of the 48-visit chart and of the block chart. */
  tickDigits: number
  blockTickDigits: number
  lines: readonly MetricLine[]
}

export const METRICS: Record<MetricId, MetricSpec> = {
  entropy: {
    id: 'entropy',
    pill: 'Routing Spread (Entropy)',
    meaning: 'How evenly routing spreads across all 128 experts, from 0 (one expert) to 4.85 (all 128 equally). Lower means more focused routing.',
    takeaway: 'Inside every 6-layer block, routing starts spread out at step 1 and narrows through step 5, moving opposite to explanation scores (green).',
    blockTakeaway: 'At each block start (Position 0), routing spreads out and explanation scores dip. By Position 4 (penultimate layer), routing focuses and explanation scores peak.',
    digits: 3,
    tickDigits: 1,
    blockTickDigits: 1,
    lines: [
      {
        field: 'entropy_sigmoid_mean',
        label: 'Routing entropy',
        compact: 'Routing entropy',
        short: 'Entropy',
        ciField: 'entropy_sigmoid_ci95',
        blockField: 'core36_entropy_sig',
      },
    ],
  },
  margin: {
    id: 'margin',
    pill: 'Selection Gap (Top 8 vs. 9)',
    meaning: 'Score gap between the 8th expert (last chosen) and the 9th expert (first left out). Higher means more decisive selection.',
    takeaway: 'Selection grows more decisive toward the end of each 6-layer block, rising alongside explanation scores before resetting at the next block.',
    blockTakeaway: 'The score gap between chosen and unchosen experts widens steadily from Position 0 to Position 4, matching the rise in explanation scores.',
    digits: 4,
    tickDigits: 2,
    blockTickDigits: 3,
    lines: [
      {
        field: 'top8_vs_top9_margin_mean',
        label: 'Selection gap (top 8 vs. 9)',
        compact: 'Selection gap',
        short: 'Gap',
        ciField: 'top8_vs_top9_margin_ci95',
        blockField: 'core36_margin',
      },
    ],
  },
  effexp: {
    id: 'effexp',
    pill: 'Active Experts',
    meaning: 'How many of the 128 experts effectively share the token workload. Low numbers mean a few universal hubs handle most tokens.',
    takeaway: 'At loop exit L17, active experts plunge to 19.6 on Pass 1 (V17) and 27.7 on Pass 2 (V29) as a few hubs absorb most tokens, then jump to 93.2 on Pass 3 (V41).',
    blockTakeaway: 'Workload stays spread across Positions 0 to 4 and narrows at Position 5 (full attention), pulled down by Layer 17 hubs on Passes 1 and 2.',
    digits: 1,
    tickDigits: 0,
    blockTickDigits: 0,
    lines: [{ field: 'marginal_effective_experts', label: 'Active experts', compact: 'Active experts', short: 'Experts' }],
  },
  vocab: {
    id: 'vocab',
    pill: 'Current vs. Next Word',
    meaning: 'How strongly expert choice depends on the current word (solid) versus the next predicted word (dashed), from 0 (independent) to 1 (word-locked).',
    takeaway: 'Current-word specialization peaks in Prelude and late-block layers alongside explanation scores, while next-word specialization rises with depth and overtakes it at V47.',
    blockTakeaway: 'Current-word specialization climbs from Position 0 to Position 4 alongside explanation scores, while next-word specialization changes little within a block.',
    digits: 3,
    tickDigits: 2,
    blockTickDigits: 2,
    lines: [
      {
        field: 'vocab_spec_input_top8',
        label: 'Current-word specialization',
        compact: 'Current-word',
        short: 'Input',
        blockField: 'core36_vocab_in_top8',
      },
      {
        field: 'vocab_spec_next_top8',
        label: 'Next-word specialization',
        compact: 'Next-word',
        short: 'Next',
        blockField: 'core36_vocab_next_top8',
        dashed: true,
      },
    ],
  },
  effd: {
    id: 'effd',
    pill: 'Topic Breadth',
    meaning: 'Effective number of text topics each expert fires on (out of 6 topics). Near 1 means a single-topic specialist; near 6 means a generalist.',
    takeaway: 'Experts act mostly as broad generalists early in the network and narrow onto specific topics (like code or foreign languages) in Pass 3 and Coda.',
    blockTakeaway: 'Topic breadth stays steady through Positions 0 to 4 and narrows slightly at Position 5 as full attention brings in wider context.',
    digits: 2,
    tickDigits: 1,
    blockTickDigits: 1,
    lines: [{ field: 'mean_effective_domains', label: 'Topics used (out of 6)', compact: 'Topics used', short: 'Topics' }],
  },
}

export function isInScope(visit: number, scope: Scope): boolean {
  return scope === 'all48' || visitInfo(visit).isCore
}

/** The next or the previous visit in scope, or null at the end. From no visit, the next one is the first. */
export function stepVisit(from: number | null, step: 1 | -1, scope: Scope): number | null {
  const inScope = ALL_VISITS.filter((visit) => isInScope(visit, scope))
  if (from === null) return step === 1 ? (inScope[0] ?? null) : null
  const target = step === 1 ? inScope.find((visit) => visit > from) : inScope.findLast((visit) => visit < from)
  return target ?? null
}

/** Mean of a visit field over the core visits at one position inside a block of six. */
export function coreMeanAtPosition(visits: readonly VisitRecord[], field: MetricField, position: number): number | null {
  return mean(visits.filter((visit) => visitInfo(visit.visit).isCore && visit.pos_in_block === position).map((visit) => visit[field]))
}
