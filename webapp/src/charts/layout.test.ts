import { describe, expect, test } from 'vitest'
import { nearestVisit, RAIL_METRICS, visitLayout } from './layout'

describe('visitLayout', () => {
  const layout = visitLayout(1200, RAIL_METRICS.lg)

  test('lays out 48 cells in 8 capsules that fill the width', () => {
    expect(layout.cells).toHaveLength(48)
    expect(layout.blocks).toHaveLength(8)
    const last = layout.blocks[7]
    expect(last.x + last.width).toBeCloseTo(1200)
    expect(layout.blocks[0].x).toBe(0)
  })

  test('keeps cells in order and inside their capsule', () => {
    for (const cell of layout.cells) {
      const block = layout.blocks[Math.floor(cell.visit / 6)]
      expect(cell.x).toBeGreaterThanOrEqual(block.x)
      expect(cell.x + layout.cell).toBeLessThanOrEqual(block.x + block.width + 1e-9)
      if (cell.visit > 0) expect(cell.x).toBeGreaterThan(layout.cells[cell.visit - 1].x)
    }
  })

  test('spans stages over the right capsules', () => {
    const byStage = Object.fromEntries(layout.stages.map((stage) => [stage.stage, stage]))
    expect(byStage.prelude.x).toBe(layout.blocks[0].x)
    expect(byStage.pass_1.x).toBe(layout.blocks[1].x)
    expect(byStage.pass_1.x + byStage.pass_1.width).toBeCloseTo(layout.blocks[2].x + layout.blocks[2].width)
    expect(byStage.coda.x).toBe(layout.blocks[7].x)
  })

  test('puts stage boundaries in the gap before visits 6, 18, 30 and 42', () => {
    expect(layout.boundaries.map((boundary) => boundary.visit)).toEqual([6, 18, 30, 42])
    for (const boundary of layout.boundaries) {
      const before = layout.blocks[boundary.visit / 6 - 1]
      const after = layout.blocks[boundary.visit / 6]
      expect(boundary.x).toBeGreaterThan(before.x + before.width)
      expect(boundary.x).toBeLessThan(after.x)
    }
  })

  test('never gives a cell a negative width on a narrow container', () => {
    expect(visitLayout(40, RAIL_METRICS.lg).cell).toBeGreaterThan(0)
  })
})

describe('nearestVisit', () => {
  const layout = visitLayout(1200, RAIL_METRICS.lg)

  test('returns the visit under a cell centre', () => {
    expect(nearestVisit(layout, layout.cells[23].cx)).toBe(23)
  })

  test('clamps to the ends', () => {
    expect(nearestVisit(layout, -50)).toBe(0)
    expect(nearestVisit(layout, 5000)).toBe(47)
  })
})
