// Expert and neuron addressing. Neuronpedia numbers the neurons of a visit as
// flat_index = expert * units_per_expert + unit.

export const NEURONPEDIA_MODEL_ID = 'inkling-2-mini'
export const NEURONPEDIA_BASE = 'https://www.neuronpedia.org'

export function flatIndex(expert: number, unit: number, unitsPerExpert: number): number {
  return expert * unitsPerExpert + unit
}

export function expertOfFlatIndex(index: number, unitsPerExpert: number): { expert: number; unit: number } {
  return { expert: Math.floor(index / unitsPerExpert), unit: index % unitsPerExpert }
}

/** Neuron dashboard on Neuronpedia for one visit and flat neuron index. */
export function neuronpediaUrl(visit: number, flat: number, modelId: string = NEURONPEDIA_MODEL_ID): string {
  return `${NEURONPEDIA_BASE}/${modelId}/${visit}/${flat}`
}

/** Model release page on Neuronpedia. */
export function neuronpediaModelUrl(modelId: string = NEURONPEDIA_MODEL_ID): string {
  return `${NEURONPEDIA_BASE}/${modelId}`
}

/** Jaccard overlap of two expert sets. Returns null when both are empty. */
export function jaccard(a: readonly number[], b: readonly number[]): number | null {
  const setA = new Set(a)
  const setB = new Set(b)
  if (setA.size === 0 && setB.size === 0) return null
  let shared = 0
  for (const value of setA) if (setB.has(value)) shared += 1
  return shared / (setA.size + setB.size - shared)
}

export interface RankedExpert {
  expert: number
  /** Routing weight, when the trace carries weights. */
  weight: number | null
}

/**
 * Pairs expert ids with their weights and orders them by weight, largest first.
 * Without weights the original order is kept.
 */
export function rankExperts(indices: readonly number[], weights?: readonly number[] | null): RankedExpert[] {
  const ranked = indices.map((expert, i) => ({ expert, weight: weights ? (weights[i] ?? null) : null }))
  if (!weights) return ranked
  return [...ranked].sort((a, b) => (b.weight ?? 0) - (a.weight ?? 0))
}

export function mean(values: readonly number[]): number | null {
  if (values.length === 0) return null
  return values.reduce((sum, value) => sum + value, 0) / values.length
}
