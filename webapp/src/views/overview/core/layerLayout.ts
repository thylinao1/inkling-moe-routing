import type { CoreLayer } from '../../../data/types'
import { TRANSITION } from '../../../lib/colors'
import { fmt, fmtP, fmtSigned, layerTag } from '../../../lib/format'
import { BLOCK_SIZE } from '../../../lib/visits'

const GROUP_GAP = 10
const LABEL_GAP = 4
const MONO_CHAR_WIDTH = 6

export interface LayerColumn {
  index: number
  layer: number
  x: number
  width: number
  cx: number
}

export interface LayerGroup {
  index: number
  x: number
  width: number
}

export interface LayerLayout {
  columns: LayerColumn[]
  groups: LayerGroup[]
}

/** The core layers in groups of six with a gap between groups, like the capsules of the visit rail. */
export function layerLayout(width: number, layers: readonly number[]): LayerLayout {
  const groupCount = Math.ceil(layers.length / BLOCK_SIZE)
  const pitch = Math.max(0, (width - (groupCount - 1) * GROUP_GAP) / layers.length)
  const columns = layers.map((layer, index) => {
    const x = index * pitch + Math.floor(index / BLOCK_SIZE) * GROUP_GAP
    return { index, layer, x, width: pitch, cx: x + pitch / 2 }
  })
  const groups = Array.from({ length: groupCount }, (_, index) => ({
    index,
    x: index * (BLOCK_SIZE * pitch + GROUP_GAP),
    width: BLOCK_SIZE * pitch,
  }))
  return { columns, groups }
}

/**
 * Layer labels that fit without touching. The emphasised layer comes first, then the ends of
 * the groups, then the rest from left to right.
 */
export function layerLabels(columns: readonly LayerColumn[], emphasised: number | null): { x: number; label: string; emphasis: boolean }[] {
  const rank = (column: LayerColumn): number => {
    if (column.layer === emphasised) return 0
    if (column.index === 0 || column.index === columns.length - 1) return 1
    const position = column.index % BLOCK_SIZE
    return position === 0 || position === BLOCK_SIZE - 1 ? 2 : 3
  }
  const halfWidth = (column: LayerColumn): number => (layerTag(column.layer).length * MONO_CHAR_WIDTH) / 2
  const kept = [...columns]
    .sort((a, b) => rank(a) - rank(b) || a.index - b.index)
    .reduce<LayerColumn[]>((done, column) => {
      const free = done.every((other) => Math.abs(other.cx - column.cx) >= halfWidth(other) + halfWidth(column) + LABEL_GAP)
      return free ? [...done, column] : done
    }, [])
  return kept.map((column) => ({ x: column.cx, label: layerTag(column.layer), emphasis: column.layer === emphasised }))
}

export interface LayerReading {
  key: string
  label: string
  value: string
  color?: string
}

/** The convergence test of one layer, listed in every hover card. */
export function convergenceReadings(layer: CoreLayer): LayerReading[] {
  return [
    { key: 'delta', label: 'P2→P3 minus P1→P2', value: fmtSigned(layer.convergence_delta_p23_minus_p12, 3) },
    { key: 'p', label: 'Wilcoxon p', value: fmtP(layer.convergence_wilcoxon_p) },
  ]
}

export interface TransitionPair {
  key: string
  label: string
  color: string
}

export const TRANSITIONS = {
  p12: { key: 'p12', label: 'P1→P2', color: TRANSITION.p12 },
  p23: { key: 'p23', label: 'P2→P3', color: TRANSITION.p23 },
} as const satisfies Record<string, TransitionPair>

export function describeLayer(layer: CoreLayer, readings: readonly LayerReading[]): string {
  return `${layerTag(layer.physical_layer)}: ${readings.map((reading) => `${reading.label} ${reading.value}`).join(', ')}`
}

export function readingWithCi(value: number, interval: readonly [number, number]): string {
  return `${fmt(value, 3)} [${fmt(interval[0], 3)}, ${fmt(interval[1], 3)}]`
}
