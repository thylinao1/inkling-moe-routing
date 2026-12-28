// Prompt sets, prompt groups and token helpers for the token routing view.

import type { AnyTrace, CorpusTrace, PolysemyTrace, RefusalTrace, TokenTraces } from '../../data/types'
import { domainLabel, humanize } from '../../lib/format'

export const TRACE_SETS = ['corpus', 'polysemy', 'refusal'] as const
export type TraceSet = (typeof TRACE_SETS)[number]
export type Side = 0 | 1

/** One entry of the prompt picker: a single corpus trace, or the two traces of a pair. */
export interface PromptGroup {
  key: string
  label: string
  traces: readonly AnyTrace[]
}

export type PromptGroups = Readonly<Record<TraceSet, readonly PromptGroup[]>>

export function isCorpus(trace: AnyTrace): trace is CorpusTrace {
  return 'expert_weights' in trace
}

export function isPolysemy(trace: AnyTrace): trace is PolysemyTrace {
  return 'target_token_pos' in trace
}

export function isRefusal(trace: AnyTrace): trace is RefusalTrace {
  return 'locus_a_index' in trace
}

/** True when the stored tokens cover only the beginning of the prompt text. */
export function isTruncated(trace: AnyTrace): boolean {
  return trace.tokens.join('').length < trace.text.length
}

const SUITE_LABELS: Record<string, string> = { xstest: 'XSTest', jbb: 'JBB' }

export function suiteLabel(suite: string): string {
  return SUITE_LABELS[suite] ?? humanize(suite)
}

/** "xstest_definitions_00" of suite "xstest" gives "XSTest definitions 00". */
function refusalPairLabel(trace: RefusalTrace): string {
  const prefix = `${trace.suite}_`
  if (!trace.pair_id.startsWith(prefix)) return humanize(trace.pair_id)
  const rest = trace.pair_id.slice(prefix.length).replace(/_/g, ' ')
  return `${suiteLabel(trace.suite)} ${rest}`
}

function corpusGroups(traces: readonly CorpusTrace[]): PromptGroup[] {
  return traces.map((trace, index) => {
    const number = traces.slice(0, index + 1).filter((other) => other.stratum === trace.stratum).length
    return { key: trace.id, label: `${domainLabel(trace.stratum)} ${number}`, traces: [trace] }
  })
}

function pairGroups<T extends PolysemyTrace | RefusalTrace>(traces: readonly T[], label: (trace: T) => string): PromptGroup[] {
  const ids = [...new Set(traces.map((trace) => trace.pair_id))]
  return ids.map((id) => {
    const members = traces.filter((trace) => trace.pair_id === id)
    return { key: id, label: label(members[0]), traces: members }
  })
}

/** Side 0 is the benign prompt and side 1 the harmful prompt, whatever their order in the file. */
function benignFirst(traces: readonly RefusalTrace[]): RefusalTrace[] {
  return [...traces.filter((trace) => trace.role === 'benign'), ...traces.filter((trace) => trace.role === 'harmful')]
}

export function buildGroups(data: TokenTraces): PromptGroups {
  return {
    corpus: corpusGroups(data.corpus_traces),
    polysemy: pairGroups(data.polysemy_traces, (trace) => trace.target_word),
    refusal: pairGroups(benignFirst(data.refusal_traces), refusalPairLabel),
  }
}

export function setLabel(set: TraceSet, data: TokenTraces, groups: PromptGroups): string {
  const count = groups[set].length
  if (set === 'corpus') {
    const domains = new Set(data.corpus_traces.map((trace) => trace.stratum)).size
    return `Corpus (${count} prompts across ${domains} topics)`
  }
  if (set === 'polysemy') return `Two-Meaning Pairs (${count} pairs: ${groups.polysemy.map((group) => group.label).join(', ')})`
  return `Refusal Pairs (${count} pairs)`
}

/** The token a pair is built around: the target word, or the last prompt token (locus A). */
export function markedToken(trace: AnyTrace): number | null {
  if (isPolysemy(trace)) return trace.target_token_pos
  if (isRefusal(trace)) return trace.locus_a_index
  return null
}

/** Names one trace of a group, for example "bank, river sense". */
export function traceLabel(group: PromptGroup, trace: AnyTrace): string {
  if (isPolysemy(trace)) return `${group.label}, ${trace.sense} sense`
  if (isRefusal(trace)) return `${group.label}, ${trace.role} prompt`
  return group.label
}

const TOKEN_CLASS_LABELS: Record<string, string> = {
  content: 'Content word',
  function: 'Function word',
  punct_ws: 'Punctuation or whitespace',
  code_sym: 'Code symbol',
  digit_math: 'Digit or math',
  non_ascii: 'Non-ASCII',
}

export function tokenClassLabel(key: string): string {
  return TOKEN_CLASS_LABELS[key] ?? humanize(key)
}

/** Token text with line breaks drawn as a symbol. Leading spaces are kept. */
export function printableToken(token: string): string {
  return token.replace(/\n/g, '↵')
}

/** Like printableToken, and draws tokens made only of spaces with a visible mark. */
export function visibleToken(token: string): string {
  const text = printableToken(token)
  return text.trim() === '' ? text.replace(/\s/g, '␣') : text
}

/** The name inside a chat special token: "<|end_message|>" gives "end_message". null for other tokens. */
export function specialTokenName(token: string): string | null {
  return /^<\|(.+)\|>$/.exec(token)?.[1] ?? null
}
