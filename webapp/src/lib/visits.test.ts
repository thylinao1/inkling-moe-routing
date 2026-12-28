import { readFileSync } from 'node:fs'
import { describe, expect, test } from 'vitest'
import type { LoopOverview } from '../data/types'
import {
  ALL_VISITS,
  blockVisits,
  coordLabel,
  coreLayerIndex,
  coreLayerVisits,
  isCoreLayer,
  passLabel,
  siblingVisits,
  STAGE_BOUNDARIES,
  stageOf,
  visitInfo,
} from './visits'

const overview = JSON.parse(
  readFileSync(new URL('../../../data/webapp_bundle/loop_overview_48visits.json', import.meta.url), 'utf8'),
) as LoopOverview

describe('visitInfo', () => {
  test('agrees with the metadata of every visit in the data bundle', () => {
    expect(overview.visits_48).toHaveLength(48)
    for (const record of overview.visits_48) {
      const info = visitInfo(record.visit)
      expect(info.physicalLayer).toBe(record.physical_layer)
      expect(info.passNum).toBe(record.pass_num)
      expect(info.stage).toBe(record.stage)
      expect(info.unrolledBlock).toBe(record.unrolled_block)
      expect(info.posInBlock).toBe(record.pos_in_block)
      expect(info.isBlockStart).toBe(record.is_block_start)
      expect(info.isBlockEnd).toBe(record.is_block_end)
      expect(info.isFullAttention).toBe(record.is_full_attention)
    }
  })

  test('rejects visits outside 0 to 47', () => {
    expect(() => visitInfo(48)).toThrow(RangeError)
    expect(() => visitInfo(-1)).toThrow(RangeError)
    expect(() => visitInfo(1.5)).toThrow(RangeError)
  })
})

describe('core layers', () => {
  test('agree with the visits listed per core layer in the data bundle', () => {
    for (const layer of overview.core_layers_12) {
      expect(coreLayerVisits(layer.physical_layer)).toEqual(layer.visits)
    }
  })

  test('layer 11 runs at visits 11, 23 and 35', () => {
    expect(coreLayerVisits(11)).toEqual([11, 23, 35])
    expect(coreLayerIndex(11)).toBe(5)
  })

  test('layers outside the loop are rejected', () => {
    expect(isCoreLayer(5)).toBe(false)
    expect(isCoreLayer(18)).toBe(false)
    expect(() => coreLayerVisits(5)).toThrow(RangeError)
  })
})

describe('siblingVisits', () => {
  test('returns the other two passes of a looped visit', () => {
    expect(siblingVisits(35)).toEqual([11, 23])
    expect(siblingVisits(16)).toEqual([28, 40])
  })

  test('is empty in the prelude and the coda', () => {
    expect(siblingVisits(3)).toEqual([])
    expect(siblingVisits(44)).toEqual([])
  })
})

describe('labels', () => {
  test('formats a looped visit with its pass', () => {
    expect(coordLabel(35)).toBe('V35 · L11 · P3')
    expect(passLabel(6)).toBe('P1')
  })

  test('names the stage outside the loop', () => {
    expect(coordLabel(2)).toBe('V2 · L2 · Prelude')
    expect(coordLabel(42)).toBe('V42 · L18 · Coda')
  })
})

describe('stages and blocks', () => {
  test('stage boundaries sit at visits 6, 18, 30 and 42', () => {
    expect(STAGE_BOUNDARIES).toEqual([6, 18, 30, 42])
  })

  test('every visit belongs to exactly one stage', () => {
    for (const visit of ALL_VISITS) {
      const stage = stageOf(visit)
      expect(visit).toBeGreaterThanOrEqual(stage.start)
      expect(visit).toBeLessThanOrEqual(stage.end)
    }
  })

  test('block 8 holds visits 42 to 47', () => {
    expect(blockVisits(8)).toEqual([42, 43, 44, 45, 46, 47])
  })
})
