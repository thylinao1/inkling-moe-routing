import { useEffect, useState } from 'react'
import type {
  ExpertAtlas,
  LoopOverview,
  ParityControls,
  RefusalDiffs,
  TokenTraces,
} from './types'

export interface AppData {
  overview: LoopOverview
  atlas: ExpertAtlas
  traces: TokenTraces
  refusal: RefusalDiffs
  parity: ParityControls
}

const BUNDLES = {
  overview: './data/loop_overview_48visits.json',
  atlas: './data/expert_atlas.json',
  traces: './data/showcase_token_traces.json',
  refusal: './data/refusal_diffs.json',
  parity: './data/parity_and_controls.json',
} as const

async function fetchJson<T>(url: string): Promise<T> {
  const res = await fetch(url)
  if (!res.ok) throw new Error(`Could not load ${url} (HTTP ${res.status})`)
  return (await res.json()) as T
}

export function useAppData() {
  const [data, setData] = useState<AppData | null>(null)
  const [error, setError] = useState<string | null>(null)

  useEffect(() => {
    let active = true
    Promise.all([
      fetchJson<LoopOverview>(BUNDLES.overview),
      fetchJson<ExpertAtlas>(BUNDLES.atlas),
      fetchJson<TokenTraces>(BUNDLES.traces),
      fetchJson<RefusalDiffs>(BUNDLES.refusal),
      fetchJson<ParityControls>(BUNDLES.parity),
    ])
      .then(([overview, atlas, traces, refusal, parity]) => {
        if (active) setData({ overview, atlas, traces, refusal, parity })
      })
      .catch((err: unknown) => {
        if (active) setError(err instanceof Error ? err.message : 'Failed to load data')
      })
    return () => {
      active = false
    }
  }, [])

  return { data, error }
}

export const PASS_COLORS: Record<0 | 1 | 2 | 3, string> = {
  0: '#64748b',
  1: '#0284c7',
  2: '#4f46e5',
  3: '#d97706',
}

export const DOMAIN_LABELS: Record<string, string> = {
  prose: 'Prose',
  code: 'Code',
  math_symbolic: 'Math',
  multihop_reasoning: 'Multi-hop',
  multilingual: 'Multilingual',
  conversational_instruction: 'Conversation',
}

export const DOMAIN_COLORS: Record<string, string> = {
  prose: '#0284c7',
  code: '#0d9488',
  math_symbolic: '#7c3aed',
  multihop_reasoning: '#d97706',
  multilingual: '#db2777',
  conversational_instruction: '#059669',
}

export function domainLabel(key: string): string {
  const clean = key.replace(/_/g, ' ').trim()
  return DOMAIN_LABELS[key] ?? clean.charAt(0).toUpperCase() + clean.slice(1)
}

export interface VisitMeta {
  visit: number
  layer: number
  passNum: 0 | 1 | 2 | 3
  stageName: string
  isCore: boolean
}

export function visitMeta(visit: number): VisitMeta {
  if (visit <= 5) return { visit, layer: visit, passNum: 0, stageName: 'Prelude', isCore: false }
  if (visit <= 17) return { visit, layer: visit, passNum: 1, stageName: 'Pass 1', isCore: true }
  if (visit <= 29) return { visit, layer: visit - 12, passNum: 2, stageName: 'Pass 2', isCore: true }
  if (visit <= 41) return { visit, layer: visit - 24, passNum: 3, stageName: 'Pass 3', isCore: true }
  return { visit, layer: visit - 24, passNum: 0, stageName: 'Coda', isCore: false }
}

export function visitCoord(visit: number): string {
  const m = visitMeta(visit)
  const p = m.isCore ? `P${m.passNum}` : m.stageName
  return `V${m.visit} · L${m.layer} · ${p}`
}

export function coreVisitsOf(layer: number): [number, number, number] {
  return [layer, layer + 12, layer + 24]
}

export function fmtPct(value: number | null | undefined, digits = 1): string {
  if (value === null || value === undefined || Number.isNaN(value)) return 'n/a'
  return `${(value * 100).toFixed(digits)}%`
}

export function fmtNum(value: number | null | undefined, digits = 2): string {
  if (value === null || value === undefined || Number.isNaN(value)) return 'n/a'
  return value.toFixed(digits)
}

export function fmtSigned(value: number | null | undefined, digits = 1): string {
  if (value === null || value === undefined || Number.isNaN(value)) return 'n/a'
  const sign = value < 0 ? '−' : '+'
  return `${sign}${Math.abs(value).toFixed(digits)}`
}

export function neuronpediaModelUrl(): string {
  return 'https://www.neuronpedia.org/inkling-2-mini'
}
