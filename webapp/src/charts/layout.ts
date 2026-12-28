// Shared horizontal geometry for anything drawn over the 48 visits.
// The visit rail and every 48-visit plot use the same layout, so a column in a chart sits exactly
// above its cell in the rail. Visits are grouped into 8 capsules of 6 (the AttnRes blocks).

import { BLOCK_SIZE, N_BLOCKS, N_VISITS, STAGES, STAGE_BOUNDARIES } from '../lib/visits'
import type { Stage } from '../data/types'

export interface RailMetrics {
  /** Space between two capsules. */
  capsuleGap: number
  /** Padding inside a capsule, around its six cells. */
  capsulePad: number
  /** Space between two cells of the same capsule. */
  cellGap: number
}

export type RailSize = 'lg' | 'md' | 'sm'

export const RAIL_METRICS: Record<RailSize, RailMetrics> = {
  lg: { capsuleGap: 8, capsulePad: 4, cellGap: 2 },
  md: { capsuleGap: 6, capsulePad: 3, cellGap: 2 },
  sm: { capsuleGap: 4, capsulePad: 2, cellGap: 1 },
}

export interface CellBox {
  visit: number
  /** Left edge. */
  x: number
  /** Centre. */
  cx: number
}

export interface BlockBox {
  /** 0 to 7. */
  index: number
  x: number
  width: number
}

export interface StageBox {
  stage: Stage
  label: string
  passNum: 0 | 1 | 2 | 3
  x: number
  width: number
}

export interface VisitLayout {
  width: number
  /** Width of one cell. */
  cell: number
  cells: CellBox[]
  blocks: BlockBox[]
  stages: StageBox[]
  /** x of the stage boundaries, in the gap before visits 6, 18, 30 and 42. */
  boundaries: { visit: number; x: number }[]
}

const MIN_CELL = 3

/** Lays out the 48 visits across `width` pixels. */
export function visitLayout(width: number, metrics: RailMetrics = RAIL_METRICS.lg): VisitLayout {
  const { capsuleGap, capsulePad, cellGap } = metrics
  const fixed = (N_BLOCKS - 1) * capsuleGap + N_BLOCKS * 2 * capsulePad + N_BLOCKS * (BLOCK_SIZE - 1) * cellGap
  const cell = Math.max(MIN_CELL, (width - fixed) / N_VISITS)
  const blockWidth = 2 * capsulePad + BLOCK_SIZE * cell + (BLOCK_SIZE - 1) * cellGap

  const blocks: BlockBox[] = Array.from({ length: N_BLOCKS }, (_, index) => ({
    index,
    x: index * (blockWidth + capsuleGap),
    width: blockWidth,
  }))

  const cells: CellBox[] = Array.from({ length: N_VISITS }, (_, visit) => {
    const block = blocks[Math.floor(visit / BLOCK_SIZE)]
    const x = block.x + capsulePad + (visit % BLOCK_SIZE) * (cell + cellGap)
    return { visit, x, cx: x + cell / 2 }
  })

  const stages: StageBox[] = STAGES.map((span) => {
    const first = blocks[Math.floor(span.start / BLOCK_SIZE)]
    const last = blocks[Math.floor(span.end / BLOCK_SIZE)]
    return { stage: span.stage, label: span.label, passNum: span.passNum, x: first.x, width: last.x + last.width - first.x }
  })

  const boundaries = STAGE_BOUNDARIES.map((visit) => {
    const next = blocks[visit / BLOCK_SIZE]
    return { visit, x: next.x - capsuleGap / 2 }
  })

  return { width, cell, cells, blocks, stages, boundaries }
}

/** The visit whose cell centre is closest to x. */
export function nearestVisit(layout: VisitLayout, x: number): number {
  let best = 0
  let bestDistance = Number.POSITIVE_INFINITY
  for (const cell of layout.cells) {
    const distance = Math.abs(cell.cx - x)
    if (distance < bestDistance) {
      best = cell.visit
      bestDistance = distance
    }
  }
  return best
}
