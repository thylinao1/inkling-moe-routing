// Row model of the expert table: which values are usable, the filters and the text search.

import type { AtlasExpert, AtlasVisit } from '../../data/types'
import { domainLabel, fmt, fmtPct } from '../../lib/format'

export const PASS_LOCKED_MIN_SHARE = 0.7
export const HUB_MIN_RATE = 0.4
export const SPECIALIST_MAX_DOMAINS = 2.5
export const HIGH_COHERENCE_MIN_Z = 5

export const FILTERS = ['all', 'locked', 'hubs', 'specialists', 'coherent'] as const
export type ExpertFilter = (typeof FILTERS)[number]

export interface ExpertRow {
  id: number
  data: AtlasExpert
  /** False when the expert has no scored neurons on this visit. Its coherence values are then placeholders. */
  scored: boolean
  coherence: number | null
  z: number | null
  /** null when no corpus token selects the expert: the bundle then carries a placeholder domain. */
  domain: string | null
  effectiveDomains: number | null
  /** Lower-case text the search runs on. */
  searchText: string
}

export function toRow(data: AtlasExpert): ExpertRow {
  const scored = data.top_pos.length > 0 || data.top_neg.length > 0
  const used = data.activation_rate > 0
  const domain = used ? data.dominant_domain : null
  const descriptions = [...data.top_pos, ...data.top_neg].map((neuron) => neuron.description)
  return {
    id: data.expert,
    data,
    scored,
    coherence: scored ? data.intra_coherence : null,
    z: scored ? data.coherence_z_vs_null : null,
    domain,
    effectiveDomains: used ? data.effective_domains : null,
    searchText: [domain ? domainLabel(domain) : '', ...descriptions].join('\n').toLowerCase(),
  }
}

export function toRows(visit: AtlasVisit): ExpertRow[] {
  return visit.experts.map(toRow)
}

const FILTER_TESTS: Record<ExpertFilter, (row: ExpertRow) => boolean> = {
  all: () => true,
  locked: (row) => row.data.pass_share !== null && Math.max(...row.data.pass_share) >= PASS_LOCKED_MIN_SHARE,
  hubs: (row) => row.data.activation_rate >= HUB_MIN_RATE,
  specialists: (row) => row.effectiveDomains !== null && row.effectiveDomains < SPECIALIST_MAX_DOMAINS,
  coherent: (row) => row.z !== null && row.z > HIGH_COHERENCE_MIN_Z,
}

export const FILTER_LABELS: Record<ExpertFilter, string> = {
  all: 'All',
  locked: `Pass-Locked (≥${fmtPct(PASS_LOCKED_MIN_SHARE, 0)})`,
  hubs: `Universal Hubs (≥${fmtPct(HUB_MIN_RATE, 0)})`,
  specialists: `Topic Specialists (< ${fmt(SPECIALIST_MAX_DOMAINS, 1)} topics)`,
  coherent: `Strong Theme (z > ${fmt(HIGH_COHERENCE_MIN_Z, 0)})`,
}

/** What a filter keeps, where its name alone could be read more than one way. */
export const FILTER_NOTES: Partial<Record<ExpertFilter, string>> = {
  locked: `At least ${fmtPct(PASS_LOCKED_MIN_SHARE, 0)} of this expert's activations happen on one pass.`,
  hubs: `Selected for at least ${fmtPct(HUB_MIN_RATE, 0)} of all tokens at this visit.`,
}

export function applyFilter(rows: readonly ExpertRow[], filter: ExpertFilter): ExpertRow[] {
  return rows.filter(FILTER_TESTS[filter])
}

const EXPERT_QUERY = /^e?(\d+)$/

/** Matches the expert number (with or without a leading E), the domain label or an explanation. */
export function applySearch(rows: readonly ExpertRow[], query: string): ExpertRow[] {
  const text = query.trim().toLowerCase()
  if (text === '') return [...rows]
  const number = EXPERT_QUERY.exec(text)
  const expert = number ? Number(number[1]) : null
  return rows.filter((row) => row.id === expert || row.searchText.includes(text))
}
