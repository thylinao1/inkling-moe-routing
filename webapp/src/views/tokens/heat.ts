// Per-token heat values of the ribbon: which quantity, over which layers, in which colour.

import type { AnyTrace } from '../../data/types'
import { TEAL, TRANSITION, normalize, tint } from '../../lib/colors'
import { mean } from '../../lib/experts'
import { layerTag, visitTag } from '../../lib/format'
import {
  CODA_START_VISIT,
  CORE_LAYER_LIST,
  CORE_START_LAYER,
  N_PASSES,
  CORE_LAYERS,
  coreLayerIndex,
  coreLayerVisits,
} from '../../lib/visits'

export const HEAT_KEYS = ['entropy', 'churn12', 'churn23'] as const
export type HeatKey = (typeof HEAT_KEYS)[number]

export const MEAN_LAYER = 'mean'
export const HEAT_LAYERS: readonly string[] = [MEAN_LAYER, ...CORE_LAYER_LIST.map(String)]

export const HEAT_LABEL: Record<HeatKey, string> = {
  entropy: 'Routing Entropy',
  churn12: 'Pass 1→2 Switching',
  churn23: 'Pass 2→3 Switching',
}

const HEAT_COLOR: Record<HeatKey, string> = {
  entropy: TEAL.fill,
  churn12: TRANSITION.p12,
  churn23: TRANSITION.p23,
}

/** Strongest tint used behind token text, so slate-800 text stays readable. */
const MAX_TINT = 0.6

const CORE_VISITS: readonly number[] = CORE_LAYER_LIST.flatMap((layer) => coreLayerVisits(layer))

export interface HeatDomain {
  lo: number
  hi: number
}

/** One value per token. `layer` is a physical core layer, or null for the mean over all of them. */
export function heatValues(trace: AnyTrace, key: HeatKey, layer: number | null): (number | null)[] {
  if (key === 'entropy') {
    const visits = layer === null ? CORE_VISITS : coreLayerVisits(layer)
    return trace.tokens.map((_, token) => mean(visits.map((visit) => trace.entropy_sigmoid[visit][token])))
  }
  const jaccard = key === 'churn12' ? trace.core_jaccard_p1_p2 : trace.core_jaccard_p2_p3
  const layers = layer === null ? CORE_LAYER_LIST : [layer]
  return trace.tokens.map((_, token) => mean(layers.map((item) => 1 - jaccard[coreLayerIndex(item)][token])))
}

/** Shared range over every displayed trace, so the two ribbons of a pair are comparable. */
export function heatDomain(lists: readonly (readonly (number | null)[])[]): HeatDomain | null {
  const values = lists.flat().filter((value) => value !== null)
  if (values.length === 0) return null
  return { lo: Math.min(...values), hi: Math.max(...values) }
}

export function heatFill(key: HeatKey, value: number | null, domain: HeatDomain | null): string {
  if (value === null || !domain) return 'transparent'
  return tint(HEAT_COLOR[key], normalize(value, domain.lo, domain.hi) * MAX_TINT)
}

export function heatGradient(key: HeatKey): string {
  return `linear-gradient(to right, ${tint(HEAT_COLOR[key], 0)}, ${tint(HEAT_COLOR[key], MAX_TINT)})`
}

/** Index of the largest value; 0 when there is none. */
export function hottestToken(values: readonly (number | null)[]): number {
  return values.reduce<number>((best, value, index) => ((value ?? -Infinity) > (values[best] ?? -Infinity) ? index : best), 0)
}

/** States exactly what the colour of a token averages and how to read darker shading. */
export function describeHeat(key: HeatKey, layer: number | null): string {
  if (key === 'entropy') {
    const scale = 'Higher (darker) means routing spreads more evenly across experts (from 0 to 4.85).'
    if (layer === null) {
      return `Average routing entropy over the ${CORE_VISITS.length} looped visits (${visitTag(CORE_START_LAYER)} to ${visitTag(CODA_START_VISIT - 1)}). ${scale}`
    }
    const [first, second, third] = coreLayerVisits(layer).map(visitTag)
    return `Average routing entropy over the ${N_PASSES} passes of ${layerTag(layer)} (${first}, ${second}, ${third}). ${scale}`
  }
  const from = key === 'churn12' ? 1 : 2
  const scale = '0 means the same 8 experts fired on both passes; 1 means all 8 changed.'
  const what = `Expert switching (1 minus top-8 overlap) from Pass ${from} to Pass ${from + 1}`
  if (layer === null) return `${what}, averaged over the ${CORE_LAYERS} looped layers. ${scale}`
  const visits = coreLayerVisits(layer)
  return `${what} of ${layerTag(layer)} (${visitTag(visits[from - 1])} to ${visitTag(visits[from])}). ${scale}`
}
