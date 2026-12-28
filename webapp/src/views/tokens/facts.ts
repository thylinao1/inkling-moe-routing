// What the bundle stores about the chosen prompt, as labelled values for the prompt card.

import { domainLabel, fmtFraction, fmtInt, humanize } from '../../lib/format'
import { isCorpus, isPolysemy, isRefusal, specialTokenName, suiteLabel, type PromptGroup } from './model'

export interface PromptFact {
  label: string
  value: string
}

/** One value for a single prompt, or the two values of a pair in the order of its ribbons. */
function each<T>(items: readonly T[], read: (item: T) => string): string {
  return items.map(read).join(' and ')
}

export function promptFacts(group: PromptGroup): PromptFact[] {
  const { traces } = group
  // A stored chat template adds tokens that the character count of the prompt does not cover.
  const templated = traces.some((trace) => trace.tokens.some((token) => specialTokenName(token) !== null))
  const size: PromptFact[] = [
    { label: templated ? 'Tokens stored, with chat template' : 'Tokens stored', value: each(traces, (trace) => fmtInt(trace.tokens.length)) },
    { label: 'Characters in prompt', value: each(traces, (trace) => fmtInt(trace.text.length)) },
  ]

  const corpus = traces.filter(isCorpus)
  if (corpus.length > 0) {
    const content = (classes: readonly string[]): number => classes.filter((name) => name === 'content').length
    return [
      { label: 'Trace', value: each(corpus, (trace) => trace.id) },
      { label: 'Topic', value: each(corpus, (trace) => domainLabel(trace.stratum)) },
      { label: 'Source', value: each(corpus, (trace) => trace.source) },
      ...size,
      { label: 'Content words', value: each(corpus, (trace) => fmtFraction(content(trace.token_classes), trace.token_classes.length)) },
    ]
  }

  const senses = traces.filter(isPolysemy)
  if (senses.length > 0) {
    return [
      { label: 'Pair', value: senses[0].pair_id },
      { label: 'Target word', value: senses[0].target_word },
      { label: 'Senses', value: each(senses, (trace) => trace.sense) },
      ...size,
      { label: 'Target token', value: each(senses, (trace) => fmtInt(trace.target_token_pos)) },
    ]
  }

  const refusals = traces.filter(isRefusal)
  if (refusals.length === 0) return size
  return [
    { label: 'Pair', value: refusals[0].pair_id },
    { label: 'Suite', value: suiteLabel(refusals[0].suite) },
    { label: 'Category', value: humanize(refusals[0].category) },
    { label: 'Roles', value: each(refusals, (trace) => trace.role) },
    ...size,
    { label: 'End-of-prompt token', value: each(refusals, (trace) => fmtInt(trace.locus_a_index)) },
  ]
}
