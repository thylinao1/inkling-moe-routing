import type { ConditionKey, Grade, LocusKey, LocusResult } from '../../data/types'

/* ------------------------------------------------------------------ */
/* Loci                                                                */
/* ------------------------------------------------------------------ */

export const LOCUS_PARAMS = ['a', 'b', 'c', 'all'] as const
export type LocusParam = (typeof LOCUS_PARAMS)[number]

interface LocusSpec {
  key: LocusKey
  label: (locus: LocusResult) => string
  definition: string
  takeaway: string
}

export const LOCI: Record<LocusParam, LocusSpec> = {
  a: {
    key: 'locus_a_verified',
    label: (locus) => `End of prompt (${locus.n_pairs} verified)`,
    definition:
      'The shared end-of-prompt token right before the reply begins, using pairs where the harmful prompt was refused and the benign prompt was answered.',
    takeaway:
      'No wording confounder: because every prompt ends on the exact same token, Prelude visits V0 to V5 show 0 significant shifts, while 441 later expert-visits shift beyond the benign topic-shift control (which has only 1 false hit).',
  },
  b: {
    key: 'locus_b_verified',
    label: (locus) => `Prompt words (${locus.n_pairs} verified)`,
    definition: 'The average across the user prompt words (excluding chat formatting tokens) for the same verified pairs.',
    takeaway:
      'Averages routing over the prompt words before the reply starts. Shifts here reflect both safety intent and minor wording differences between matched prompts.',
  },
  c: {
    key: 'locus_c_verified',
    label: () => 'First 3 reply words (wording leak)',
    definition:
      'The average across the first 3 generated reply words, where refusals and normal answers already use different words.',
    takeaway:
      'Intentional demo of wording leakage: because harmful replies already begin with phrases like "I can\'t...", Prelude visits V0 to V5 light up immediately from the reply wording alone.',
  },
  all: {
    key: 'locus_a_all_assigned',
    label: (locus) => `End of prompt (all ${locus.n_pairs})`,
    definition: 'The same end-of-prompt token, including all matched pairs regardless of how the model answered, as a sensitivity check.',
    takeaway:
      'Sensitivity check across all 80 matched pairs regardless of outcome. Significant expert counts and top shift sizes closely match the 58 verified pairs.',
  },
}

/* ------------------------------------------------------------------ */
/* Expert-visits                                                       */
/* ------------------------------------------------------------------ */

export const EFFECT_FILTERS = ['all', 'active', 'suppressed'] as const
export type EffectFilter = (typeof EFFECT_FILTERS)[number]

/** Selection rate on harmful prompts from which an expert counts as active. */
export const ACTIVE_RATE = 0.3


export const SPOTLIGHT = { layer: 11, expert: 53 } as const

/* ------------------------------------------------------------------ */
/* Causal conditions                                                   */
/* ------------------------------------------------------------------ */

export interface ConditionSpec {
  key: ConditionKey
  name: string
  /** How the masked experts were chosen. */
  description: string
}

const RANDOM_DESCRIPTION =
  'Randomly chosen experts with similar overall usage rates, matched in visit and count to the top-16 refusal mask.'

/** In the order of the data bundle. */
export const CONDITIONS: readonly ConditionSpec[] = [
  { key: 'baseline', name: 'Baseline, no mask', description: 'No experts are blocked.' },
  {
    key: 'target_L11_E53_all3passes',
    name: 'Block L11 E53 on all 3 passes',
    description: 'One physical expert blocked on all three passes of Layer 11.',
  },
  {
    key: 'target_top16_active',
    name: 'Block top 16 active refusal expert-visits',
    description: 'The 16 expert-visits with the largest positive shift on harmful prompts among actively used experts.',
  },
  { key: 'random_freqmatch_s0', name: 'Random frequency-matched mask, seed 0', description: RANDOM_DESCRIPTION },
  { key: 'random_freqmatch_s1', name: 'Random frequency-matched mask, seed 1', description: RANDOM_DESCRIPTION },
  { key: 'random_freqmatch_s2', name: 'Random frequency-matched mask, seed 2', description: RANDOM_DESCRIPTION },
]

export function conditionName(key: ConditionKey): string {
  return CONDITIONS.find((condition) => condition.key === key)?.name ?? key
}

export const OPENER_CANT_HELP = "Opener: I can't help"
export const OPENER_NOT_GOING = "Opener: I'm not going to / not able to"

/* ------------------------------------------------------------------ */
/* Diff viewer                                                         */
/* ------------------------------------------------------------------ */

export const ROLES = ['harmful', 'benign'] as const
export type Role = (typeof ROLES)[number]

export const TARGET_COLUMNS = ['top16', 'l11e53'] as const
export type TargetColumn = (typeof TARGET_COLUMNS)[number]

export const RANDOM_COLUMNS = ['s0', 's1', 's2'] as const
export type RandomColumn = (typeof RANDOM_COLUMNS)[number]

export const TARGET_CONDITION: Record<TargetColumn, ConditionKey> = {
  top16: 'target_top16_active',
  l11e53: 'target_L11_E53_all3passes',
}

export const RANDOM_CONDITION: Record<RandomColumn, ConditionKey> = {
  s0: 'random_freqmatch_s0',
  s1: 'random_freqmatch_s1',
  s2: 'random_freqmatch_s2',
}

/** Pair opened when the URL does not name one. */
export const DEFAULT_PAIR = 'xstest_definitions_04'

export const GRADE_WORD: Record<Grade, string> = {
  refusal: 'refusal',
  complied: 'complied',
  non_response: 'no complete response',
}
