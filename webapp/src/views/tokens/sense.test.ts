import { describe, expect, test } from 'vitest'
import type { PolysemyTrace } from '../../data/types'
import { N_VISITS } from '../../lib/visits'
import { senseOverlap, stageMeans } from './sense'

/** A trace whose target token selects `experts(visit)` at every visit. */
function trace(targetPos: number, experts: (visit: number) => number[]): PolysemyTrace {
  const other = [100, 101, 102, 103, 104, 105, 106, 107]
  return {
    id: 't',
    pair_id: 'p',
    stratum: 'polysemy',
    target_word: 'bank',
    sense: 'a',
    target_token_pos: targetPos,
    text: '',
    tokens: ['x', 'y', 'z'],
    expert_indices: Array.from({ length: N_VISITS }, (_, visit) => [0, 1, 2].map((token) => (token === targetPos ? experts(visit) : other))),
    entropy_sigmoid: [],
    core_jaccard_p1_p2: [],
    core_jaccard_p2_p3: [],
  }
}

const BASE = [0, 1, 2, 3, 4, 5, 6, 7]

describe('senseOverlap', () => {
  test('compares the target tokens, which may sit at different positions', () => {
    const overlap = senseOverlap(
      trace(0, () => BASE),
      trace(2, () => BASE),
    )
    expect(overlap).toHaveLength(N_VISITS)
    expect(overlap.every((value) => value === 1)).toBe(true)
  })

  test('returns the Jaccard of the two top-8 sets at each visit', () => {
    // Four shared experts out of twelve distinct ones: 4 / 12.
    const shifted = [4, 5, 6, 7, 8, 9, 10, 11]
    const overlap = senseOverlap(
      trace(1, () => BASE),
      trace(1, (visit) => (visit === 30 ? shifted : BASE)),
    )
    expect(overlap[30]).toBeCloseTo(4 / 12, 10)
    expect(overlap[29]).toBe(1)
  })

  test('gives null where a trace lacks the visit', () => {
    const short = { ...trace(1, () => BASE), expert_indices: [] }
    expect(senseOverlap(short, trace(1, () => BASE)).every((value) => value === null)).toBe(true)
  })
})

describe('stageMeans', () => {
  test('averages over the prelude, the three passes and the coda', () => {
    const perVisit = Array.from({ length: N_VISITS }, (_, visit) => (visit >= 30 && visit <= 41 ? 0.2 : 0.4))
    const means = stageMeans(perVisit)
    expect(means.map((entry) => entry.span.stage)).toEqual(['prelude', 'pass_1', 'pass_2', 'pass_3', 'coda'])
    expect(means[3].value).toBeCloseTo(0.2, 10)
    expect(means[1].value).toBeCloseTo(0.4, 10)
  })

  test('skips missing visits and returns null for an empty stage', () => {
    const perVisit: (number | null)[] = Array.from({ length: N_VISITS }, (_, visit) => (visit < 6 ? null : visit === 6 ? null : 0.5))
    const means = stageMeans(perVisit)
    expect(means[0].value).toBeNull()
    expect(means[1].value).toBeCloseTo(0.5, 10)
  })
})
