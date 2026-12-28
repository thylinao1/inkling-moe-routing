// Standalone formatting, coordinate, and Neuronpedia-matched color utilities.
// Zero app-level coupling so components can be lifted directly into hijohnnylin/neuronpedia.

import type { DiagramColorMode, MoeVisitSummary } from './types'

export const INKLING_MODEL_ID = 'inkling-2-mini'
export const NEURONPEDIA_WEB_BASE = 'https://www.neuronpedia.org/inkling-2-mini'
export const EXPERT_WIDTH = 1152
export const NUM_EXPERTS = 128

export const INKLING_LAYERS = {
  before: [0, 1, 2, 3, 4, 5],
  passes: [
    [6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17],
    [18, 19, 20, 21, 22, 23, 24, 25, 26, 27, 28, 29],
    [30, 31, 32, 33, 34, 35, 36, 37, 38, 39, 40, 41],
  ],
  after: [42, 43, 44, 45, 46, 47],
} as const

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

export function domainLabel(key: string | null | undefined): string {
  if (!key) return 'Inactive'
  const clean = key.replace(/_/g, ' ').trim()
  return DOMAIN_LABELS[key] ?? clean.charAt(0).toUpperCase() + clean.slice(1)
}

export interface VisitCoordMeta {
  visit: number
  layer: number
  passNum: 0 | 1 | 2 | 3
  stageName: string
  isCore: boolean
}

export function visitMeta(visit: number): VisitCoordMeta {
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

export function expertUnitOf(flatIndex: number): { expert: number; unit: number } | null {
  if (!Number.isInteger(flatIndex) || flatIndex < 0 || flatIndex >= NUM_EXPERTS * EXPERT_WIDTH) return null
  return { expert: Math.floor(flatIndex / EXPERT_WIDTH), unit: flatIndex % EXPERT_WIDTH }
}

export function neuronpediaFeatureUrl(visit: number, flatIndex: number): string {
  return `${NEURONPEDIA_WEB_BASE}/${visit}/${flatIndex}`
}

export function neuronpediaModelUrl(): string {
  return NEURONPEDIA_WEB_BASE
}

export function visibleToken(token: string): string {
  const withNl = token.replace(/\n/g, '↵').replace(/\t/g, '→')
  if (withNl.length > 0 && withNl.trim() === '') {
    return withNl.replace(/ /g, '␣')
  }
  return withNl.startsWith(' ') ? `·${withNl.slice(1)}` : withNl
}

export function fmtPct(value: number | null | undefined, digits = 1): string {
  if (value === null || value === undefined || !Number.isFinite(value)) return 'n/a'
  return `${(value * 100).toFixed(digits)}%`
}

export function fmtNum(value: number | null | undefined, digits = 2): string {
  if (value === null || value === undefined || !Number.isFinite(value)) return 'n/a'
  return value.toFixed(digits)
}

export function fmtSigned(value: number | null | undefined, digits = 1): string {
  if (value === null || value === undefined || !Number.isFinite(value)) return 'n/a'
  const sign = value < 0 ? '−' : '+'
  return `${sign}${Math.abs(value).toFixed(digits)}`
}

/* ------------------------------------------------------------------ */
/* Upstream-matched color scales for the 48-layer looped diagram       */
/* ------------------------------------------------------------------ */

type Rgb = [number, number, number]
const WHITE: Rgb = [255, 255, 255]
// Exact upstream Neuronpedia emerald-300 and rose-300 (looped-score-scale.tsx)
const EMERALD_300: Rgb = [110, 231, 183]
const ROSE_300: Rgb = [253, 164, 175]
const SKY_300: Rgb = [125, 211, 252]
const AMBER_300: Rgb = [252, 211, 77]

function mixRgb(a: Rgb, b: Rgb, t: number): string {
  const clamped = Math.max(0, Math.min(1, t))
  const r = Math.round(a[0] + (b[0] - a[0]) * clamped)
  const g = Math.round(a[1] + (b[1] - a[1]) * clamped)
  const bl = Math.round(a[2] + (b[2] - a[2]) * clamped)
  return `rgb(${r}, ${g}, ${bl})`
}

function medianOf(nums: number[]): number {
  const sorted = [...nums].sort((a, b) => a - b)
  const mid = sorted.length / 2
  return sorted.length % 2 === 0 ? (sorted[mid - 1] + sorted[mid]) / 2 : sorted[Math.floor(mid)]
}

export interface DiagramShade {
  background: string
  note: string
}

export function buildDiagramShades(
  visits: readonly MoeVisitSummary[],
  mode: DiagramColorMode,
): { shades: DiagramShade[]; gradient: string; lowLabel: string; highLabel: string; legendTitle: string } {
  if (mode === 'explanation') {
    const scores = visits.map((v) => v.pooled_jev_mean)
    const med = medianOf(scores)
    const fullDist = 0.07 // Exact upstream FULL_COLOR_DISTANCE
    return {
      shades: visits.map((v) => {
        const score = v.pooled_jev_mean
        const amt = Math.min(Math.abs(score - med) / fullDist, 1)
        const bg = mixRgb(WHITE, score >= med ? EMERALD_300 : ROSE_300, amt)
        return { background: bg, note: `Average Score ${score.toFixed(3)}` }
      }),
      gradient: 'linear-gradient(to right, rgb(253, 164, 175), rgb(255, 255, 255), rgb(110, 231, 183))',
      lowLabel: 'Lower',
      highLabel: 'Higher',
      legendTitle: 'Explanation Score',
    }
  }

  if (mode === 'entropy') {
    const ents = visits.map((v) => v.entropy_sigmoid_mean)
    const med = medianOf(ents)
    const fullDist = 0.25
    // Lower entropy = more focused routing (emerald-300, tracking higher explanation scores);
    // Higher entropy = broader spread (rose-300).
    return {
      shades: visits.map((v) => {
        const ent = v.entropy_sigmoid_mean
        const amt = Math.min(Math.abs(ent - med) / fullDist, 1)
        const bg = mixRgb(WHITE, ent <= med ? EMERALD_300 : ROSE_300, amt)
        return { background: bg, note: `Routing Spread ${ent.toFixed(2)} nats` }
      }),
      gradient: 'linear-gradient(to right, rgb(110, 231, 183), rgb(255, 255, 255), rgb(253, 164, 175))',
      lowLabel: 'Focused',
      highLabel: 'Broad',
      legendTitle: 'Routing Spread',
    }
  }

  // active_experts: highlight Layer 17 hub collapse (19.6 / 27.7) in warm amber/rose vs balanced visits (~100) in sky
  return {
    shades: visits.map((v) => {
      const eff = v.marginal_effective_experts
      if (eff < 70) {
        const amt = Math.min(1, (70 - eff) / 50)
        return { background: mixRgb(AMBER_300, ROSE_300, amt), note: `${eff.toFixed(1)} of 128 active experts` }
      }
      const amt = Math.min(1, (eff - 70) / 50)
      return { background: mixRgb(WHITE, SKY_300, amt), note: `${eff.toFixed(1)} of 128 active experts` }
    }),
    gradient: 'linear-gradient(to right, rgb(253, 164, 175), rgb(252, 211, 77), rgb(255, 255, 255), rgb(125, 211, 252))',
    lowLabel: 'Hub collapse',
    highLabel: 'Balanced',
    legendTitle: 'Active Experts',
  }
}
