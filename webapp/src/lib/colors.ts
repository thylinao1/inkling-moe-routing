// Colour roles for charts and data marks. The same hex values are declared as Tailwind theme
// tokens in index.css, so SVG marks and utility classes agree. Each colour has one meaning:
//   sky, indigo, amber  pass 1, pass 2, pass 3 (and the transitions that arrive at pass 2, pass 3)
//   slate               prelude, coda and neutral structure
//   emerald, rose       explanation score, in Neuronpedia's own scale
//   red                 refusal

import { stageOf, visitInfo } from './visits'

export const INK = {
  900: '#0f172a',
  800: '#1e293b',
  700: '#334155',
  600: '#475569',
  500: '#64748b',
  400: '#94a3b8',
  300: '#cbd5e1',
  200: '#e2e8f0',
  100: '#f1f5f9',
  50: '#f8fafc',
} as const

export const ACCENT = { fill: '#0284c7', text: '#0369a1', soft: '#f0f9ff', border: '#bae6fd' } as const

export const PASS = {
  0: '#64748b',
  1: '#0284c7',
  2: '#4f46e5',
  3: '#d97706',
} as const

/** Lighter fills for bars and chips that sit behind text. */
export const PASS_SOFT = {
  0: '#f1f5f9',
  1: '#e0f2fe',
  2: '#e0e7ff',
  3: '#fef3c7',
} as const

/** Darker shades for text on white. */
export const PASS_TEXT = {
  0: '#475569',
  1: '#0369a1',
  2: '#4338ca',
  3: '#b45309',
} as const

/** Pass-to-pass transitions take the colour of the pass they arrive at. */
export const TRANSITION = { p12: PASS[2], p23: PASS[3] } as const

export const POSITIVE = { fill: '#059669', text: '#047857', soft: '#ecfdf5', border: '#a7f3d0' } as const
export const REFUSAL = { fill: '#dc2626', text: '#b91c1c', soft: '#fff1f2', border: '#fecdd3' } as const
export const TEAL = { fill: '#0d9488', text: '#0f766e', soft: '#f0fdfa' } as const

export type PassNum = 0 | 1 | 2 | 3

export function passColor(passNum: number): string {
  return PASS[(passNum >= 0 && passNum <= 3 ? passNum : 0) as PassNum]
}

export function visitColor(visit: number): string {
  return PASS[visitInfo(visit).passNum]
}

export function visitTextColor(visit: number): string {
  return PASS_TEXT[stageOf(visit).passNum]
}

type Rgb = readonly [number, number, number]

function hexToRgb(hex: string): Rgb {
  const value = hex.replace('#', '')
  return [0, 2, 4].map((offset) => Number.parseInt(value.slice(offset, offset + 2), 16)) as unknown as Rgb
}

function rgbString(rgb: Rgb): string {
  return `rgb(${rgb.map((channel) => Math.round(channel)).join(', ')})`
}

function clamp01(value: number): number {
  return Math.min(1, Math.max(0, value))
}

/** Linear mix of two hex colours. amount 0 gives `from`, 1 gives `to`. */
export function mix(from: string, to: string, amount: number): string {
  const a = hexToRgb(from)
  const b = hexToRgb(to)
  const t = clamp01(amount)
  return rgbString([0, 1, 2].map((i) => a[i] + (b[i] - a[i]) * t) as unknown as Rgb)
}

/** White to `hex`, for single-hue heat tints. amount is clamped to 0..1. */
export function tint(hex: string, amount: number): string {
  return mix('#ffffff', hex, amount)
}

// Neuronpedia's explanation-score scale (apps/webapp/app/[modelId]/looped-score-scale.tsx):
// white at the median layer score, Tailwind emerald-300 above it, rose-300 below it, and full
// colour once a score is 0.07 away from the median.
const SCORE_HIGH = '#6ee7b7'
const SCORE_LOW = '#fda4af'
export const SCORE_FULL_COLOR_DISTANCE = 0.07
export const SCORE_SCALE_CSS = `linear-gradient(to right, ${SCORE_LOW}, #ffffff, ${SCORE_HIGH})`

export function median(values: readonly number[]): number {
  if (values.length === 0) return Number.NaN
  const sorted = [...values].sort((a, b) => a - b)
  const middle = Math.floor(sorted.length / 2)
  return sorted.length % 2 === 0 ? (sorted[middle - 1] + sorted[middle]) / 2 : sorted[middle]
}

export function scoreColor(score: number, medianScore: number): string {
  const amount = clamp01(Math.abs(score - medianScore) / SCORE_FULL_COLOR_DISTANCE)
  return mix('#ffffff', score >= medianScore ? SCORE_HIGH : SCORE_LOW, amount)
}

/** Maps a value from [lo, hi] to 0..1, clamped. Returns 0 when the range is empty. */
export function normalize(value: number, lo: number, hi: number): number {
  if (!(hi > lo)) return 0
  return clamp01((value - lo) / (hi - lo))
}

const DOMAIN_COLORS: Record<string, string> = {
  prose: '#475569',
  code: '#0284c7',
  math_symbolic: '#7c3aed',
  multihop_reasoning: '#0d9488',
  multilingual: '#c026d3',
  conversational_instruction: '#ca8a04',
}

/** Categorical colour for a corpus domain stratum. Used only as a small identifying mark. */
export function domainColor(key: string): string {
  return DOMAIN_COLORS[key] ?? INK[500]
}
