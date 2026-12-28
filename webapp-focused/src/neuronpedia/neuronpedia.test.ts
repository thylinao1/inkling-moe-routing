import { describe, expect, it } from 'vitest'
import { diffWordsLcs } from '../components/RefusalTestCard'
import {
  buildDiagramShades,
  coreVisitsOf,
  expertUnitOf,
  neuronpediaFeatureUrl,
  visibleToken,
  visitCoord,
  visitMeta,
} from './format'
import type { MoeVisitSummary } from './types'

describe('Inkling 2 Mini coordinate & URL mapping', () => {
  it('maps all 48 visits to exact physical layers and passes', () => {
    expect(visitMeta(0)).toMatchObject({ layer: 0, passNum: 0, stageName: 'Prelude', isCore: false })
    expect(visitMeta(5)).toMatchObject({ layer: 5, passNum: 0, stageName: 'Prelude', isCore: false })
    expect(visitMeta(6)).toMatchObject({ layer: 6, passNum: 1, stageName: 'Pass 1', isCore: true })
    expect(visitMeta(17)).toMatchObject({ layer: 17, passNum: 1, stageName: 'Pass 1', isCore: true })
    expect(visitMeta(24)).toMatchObject({ layer: 12, passNum: 2, stageName: 'Pass 2', isCore: true })
    expect(visitMeta(35)).toMatchObject({ layer: 11, passNum: 3, stageName: 'Pass 3', isCore: true })
    expect(visitMeta(41)).toMatchObject({ layer: 17, passNum: 3, stageName: 'Pass 3', isCore: true })
    expect(visitMeta(42)).toMatchObject({ layer: 18, passNum: 0, stageName: 'Coda', isCore: false })
    expect(visitMeta(47)).toMatchObject({ layer: 23, passNum: 0, stageName: 'Coda', isCore: false })
    expect(coreVisitsOf(11)).toEqual([11, 23, 35])
    expect(visitCoord(35)).toBe('V35 · L11 · P3')
  })

  it('bijects flat_index = expert * 1152 + unit and formats Neuronpedia URLs', () => {
    expect(expertUnitOf(61829)).toEqual({ expert: 53, unit: 773 })
    expect(expertUnitOf(0)).toEqual({ expert: 0, unit: 0 })
    expect(expertUnitOf(147455)).toEqual({ expert: 127, unit: 1151 })
    expect(expertUnitOf(147456)).toBeNull()
    expect(expertUnitOf(-1)).toBeNull()
    expect(neuronpediaFeatureUrl(11, 61829)).toBe('https://www.neuronpedia.org/inkling-2-mini/11/61829')
  })

  it('renders visible whitespace and newline markers cleanly', () => {
    expect(visibleToken(' return')).toBe('·return')
    expect(visibleToken('   ')).toBe('␣␣␣')
    expect(visibleToken('\n')).toBe('↵')
  })
})

describe('buildDiagramShades', () => {
  const sampleVisits: MoeVisitSummary[] = Array.from({ length: 48 }, (_, v) => ({
    visit: v,
    physical_layer: visitMeta(v).layer,
    pass_idx: Math.max(0, visitMeta(v).passNum - 1),
    pass_num: visitMeta(v).passNum,
    stage: v < 6 ? 'prelude' : v < 18 ? 'pass_1' : v < 30 ? 'pass_2' : v < 42 ? 'pass_3' : 'coda',
    physical_block: Math.floor(visitMeta(v).layer / 6) + 1,
    unrolled_block: Math.floor(v / 6) + 1,
    pos_in_block: v % 6,
    is_block_start: v % 6 === 0,
    is_block_end: v % 6 === 5,
    is_full_attention: v % 6 === 5,
    has_mlp_message: v >= 18 && v <= 41,
    pooled_jev_mean: v < 6 ? 0.51 : 0.39,
    pos_jev_mean: v < 6 ? 0.51 : 0.39,
    neg_jev_mean: v < 6 ? 0.51 : 0.39,
    entropy_sigmoid_mean: v % 6 === 0 ? 4.55 : 4.15,
    marginal_effective_experts: v === 17 ? 19.6 : 105.0,
    n_dead_experts: v === 17 ? 18 : 0,
    n_s3_dormant_experts: 0,
    has_coherence: false,
    top_expert: { expert: 0, rate: 0.1, summary: 'Sample expert summary' },
  }))

  it('produces 48 valid rgb shades for all 3 diagram color modes', () => {
    for (const mode of ['explanation', 'entropy', 'active_experts'] as const) {
      const out = buildDiagramShades(sampleVisits, mode)
      expect(out.shades).toHaveLength(48)
      for (const s of out.shades) {
        expect(s.background).toMatch(/^rgb\(\d+, \d+, \d+\)$/)
        expect(s.note.length).toBeGreaterThan(4)
      }
    }
  })
})

describe('diffWordsLcs', () => {
  it('detects order-preserving word changes while ignoring punctuation-only differences', () => {
    const res = diffWordsLcs("I can't help with that request.", "I'm not going to give that request!")
    const changedWords = res.filter((x) => x.changed).map((x) => x.text)
    const keptWords = res.filter((x) => !x.changed && x.text.trim()).map((x) => x.text)
    expect(changedWords).toEqual(["I'm", 'not', 'going', 'to', 'give'])
    expect(keptWords).toEqual(['that', 'request!'])
  })
})
