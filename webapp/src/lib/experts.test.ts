import { readFileSync } from 'node:fs'
import { describe, expect, test } from 'vitest'
import type { ExpertAtlas, LoopOverview } from '../data/types'
import { expertOfFlatIndex, flatIndex, jaccard, mean, neuronpediaUrl, rankExperts } from './experts'

const read = <T>(name: string): T =>
  JSON.parse(readFileSync(new URL(`../../../data/webapp_bundle/${name}`, import.meta.url), 'utf8')) as T

const atlas = read<ExpertAtlas>('expert_atlas.json')
const overview = read<LoopOverview>('loop_overview_48visits.json')
const UNITS = overview.architecture.intermediate_size

describe('flat neuron index', () => {
  test('reproduces every flat index and URL stored in the expert atlas', () => {
    let checked = 0
    for (const [visitKey, visit] of Object.entries(atlas.visits)) {
      for (const expert of visit.experts) {
        for (const neuron of [...expert.top_pos, ...expert.top_neg]) {
          expect(flatIndex(expert.expert, neuron.unit, UNITS)).toBe(neuron.flat_index)
          expect(neuronpediaUrl(Number(visitKey), neuron.flat_index)).toBe(neuron.url)
          checked += 1
        }
      }
    }
    expect(checked).toBeGreaterThan(1000)
  })

  test('round-trips through expert and unit', () => {
    expect(flatIndex(53, 773, 1152)).toBe(61829)
    expect(expertOfFlatIndex(61829, 1152)).toEqual({ expert: 53, unit: 773 })
  })
})

describe('jaccard', () => {
  test('is the shared share of two expert sets', () => {
    expect(jaccard([1, 2, 3, 4], [3, 4, 5, 6])).toBeCloseTo(2 / 6)
    expect(jaccard([1, 2], [1, 2])).toBe(1)
    expect(jaccard([1], [2])).toBe(0)
  })

  test('is null when both sets are empty', () => {
    expect(jaccard([], [])).toBeNull()
  })
})

describe('rankExperts', () => {
  test('orders experts by weight, largest first', () => {
    expect(rankExperts([7, 8, 9], [0.5, 2, 1])).toEqual([
      { expert: 8, weight: 2 },
      { expert: 9, weight: 1 },
      { expert: 7, weight: 0.5 },
    ])
  })

  test('keeps the given order when the trace has no weights', () => {
    expect(rankExperts([7, 8], null)).toEqual([
      { expert: 7, weight: null },
      { expert: 8, weight: null },
    ])
  })
})

describe('mean', () => {
  test('averages a list and is null when it is empty', () => {
    expect(mean([1, 2, 3])).toBe(2)
    expect(mean([])).toBeNull()
  })
})
