// Geometry of the looped-path diagram. The prelude and the coda are upright capsules. The core
// layers are drawn once as columns, with one row of cells per pass. The row pitch is chosen so that
// the first and the last row are level with the first and the last cell of the upright capsules.

import type { Stage } from '../../../data/types'
import {
  BLOCK_SIZE,
  blockVisits,
  CORE_LAYER_LIST,
  CORE_LAYERS,
  CORE_START_LAYER,
  N_BLOCKS,
  N_PASSES,
  N_VISITS,
  STAGES,
  stageOf,
  visitInfo,
  type StageSpan,
} from '../../../lib/visits'

export const CELL_HEIGHT = 40
const CELL_GAP = 2
const CAPSULE_PAD = 5
/** Cell width in the upright capsules, and the limits for a core cell. */
const SIDE_CELL = 48
const MIN_CELL = 34
const MAX_CELL = 70
/** Space between an upright capsule and the loop region. */
const MIN_SIDE_GAP = 48
/** Room for the pass name and the incoming arrow, at the left of each row. */
const PASS_COLUMN = 72
const BLOCK_GAP = 28
const REGION_PAD = 20
/** Room above the first row for the stage names and the layer tags. */
export const ROWS_TOP = 54
const REGION_BELOW = 14
const BELOW_ROWS = 22

const CORE_BLOCKS = CORE_LAYERS / BLOCK_SIZE
const SIDE_WIDTH = SIDE_CELL + 2 * CAPSULE_PAD
const ROW_HEIGHT = CELL_HEIGHT + 2 * CAPSULE_PAD
const STACK_HEIGHT = BLOCK_SIZE * CELL_HEIGHT + (BLOCK_SIZE - 1) * CELL_GAP + 2 * CAPSULE_PAD
const ROW_PITCH = (STACK_HEIGHT - ROW_HEIGHT) / (N_PASSES - 1)

export const ROWS_BOTTOM = ROWS_TOP + STACK_HEIGHT
export const DIAGRAM_HEIGHT = ROWS_BOTTOM + BELOW_ROWS

const ARROW_GAP = 3
const ARROW_HEAD = 6
const CORNER = 14
const TURN_INSET = 14

/**
 * When each stage starts to arrive, in ms. The arrow into a stage leaves a little earlier. With the
 * stagger of the cells the whole route is laid in about 1.4 s.
 */
const STAGE_DELAY: Record<Stage, number> = { prelude: 0, pass_1: 240, pass_2: 510, pass_3: 780, coda: 970 }
const ARROW_LEAD = 180

export interface LoopCell {
  visit: number
  /** Offset inside the capsule. */
  x: number
  y: number
  width: number
  /** Position inside the stage, for the stagger. */
  order: number
}

export interface LoopCapsule {
  block: number
  span: StageSpan
  x: number
  y: number
  width: number
  height: number
  delay: number
  cells: LoopCell[]
}

export interface LoopColumn {
  layer: number
  x: number
  width: number
}

export interface RouteArrow {
  id: string
  direction: 'left' | 'right'
  d: string
  /** Point of the arrowhead. Every arrow arrives from the left. */
  tip: { x: number; y: number }
  delay: number
}

export interface PassRow {
  span: StageSpan
  /** Left edge and baseline of the pass name. */
  x: number
  centre: number
}

export interface ReturnLabel {
  id: string
  x: number
  y: number
  delay: number
}

export interface LoopLayout {
  width: number
  capsules: LoopCapsule[]
  columns: LoopColumn[]
  arrows: RouteArrow[]
  rows: PassRow[]
  returns: ReturnLabel[]
  region: { x: number; width: number; height: number }
  sides: { span: StageSpan; x: number; width: number }[]
}

const capsuleWidth = (cell: number): number => BLOCK_SIZE * cell + (BLOCK_SIZE - 1) * CELL_GAP + 2 * CAPSULE_PAD
const FIXED_WIDTH = 2 * SIDE_WIDTH + PASS_COLUMN + CORE_BLOCKS * capsuleWidth(0) + (CORE_BLOCKS - 1) * BLOCK_GAP + REGION_PAD
/** Below this width the diagram keeps its size and scrolls inside its card. */
const MIN_WIDTH = FIXED_WIDTH + 2 * MIN_SIDE_GAP + CORE_LAYERS * MIN_CELL

const rowTop = (row: number): number => ROWS_TOP + row * ROW_PITCH
const rowCentre = (row: number): number => rowTop(row) + ROW_HEIGHT / 2

interface Anchors {
  cell: number
  coreX: number
  codaX: number
  blockX: (blockInPass: number) => number
}

function sideCapsule(block: number, span: StageSpan, { codaX }: Anchors): LoopCapsule {
  const isCoda = span.stage === 'coda'
  return {
    block,
    span,
    x: isCoda ? codaX : 0,
    y: ROWS_TOP,
    width: SIDE_WIDTH,
    height: STACK_HEIGHT,
    delay: STAGE_DELAY[span.stage],
    // The prelude is read downwards. The coda starts level with the last pass and is read upwards.
    cells: blockVisits(block).map((visit, index) => ({
      visit,
      x: CAPSULE_PAD,
      y: CAPSULE_PAD + (isCoda ? BLOCK_SIZE - 1 - index : index) * (CELL_HEIGHT + CELL_GAP),
      width: SIDE_CELL,
      order: visit - span.start,
    })),
  }
}

function coreCapsule(block: number, span: StageSpan, { cell, blockX }: Anchors): LoopCapsule {
  const visits = blockVisits(block)
  return {
    block,
    span,
    x: blockX((visits[0] - span.start) / BLOCK_SIZE),
    y: rowTop(span.passNum - 1),
    width: capsuleWidth(cell),
    height: ROW_HEIGHT,
    delay: STAGE_DELAY[span.stage],
    cells: visits.map((visit, index) => ({
      visit,
      x: CAPSULE_PAD + index * (cell + CELL_GAP),
      y: CAPSULE_PAD,
      width: cell,
      order: visit - span.start,
    })),
  }
}

function straight(id: string, from: number, to: number, y: number, delay: number): RouteArrow {
  const tip = to - ARROW_GAP
  return { id, direction: 'right', d: `M ${from} ${y} H ${tip - ARROW_HEAD}`, tip: { x: tip, y }, delay }
}

/** From the last prelude layer up to the first row. */
function entryArrow(regionX: number, coreX: number): RouteArrow {
  const from = rowCentre(N_PASSES - 1)
  const to = rowCentre(0)
  const middle = (SIDE_WIDTH + regionX) / 2
  const tip = coreX - ARROW_GAP
  return {
    id: 'enter',
    direction: 'right',
    d: `M ${SIDE_WIDTH} ${from} H ${middle - CORNER} Q ${middle} ${from} ${middle} ${from - CORNER} V ${to + CORNER} Q ${middle} ${to} ${middle + CORNER} ${to} H ${tip - ARROW_HEAD}`,
    tip: { x: tip, y: to },
    delay: STAGE_DELAY.pass_1 - ARROW_LEAD,
  }
}

const returnLine = (row: number): number => (rowTop(row) + ROW_HEIGHT + rowTop(row + 1)) / 2

/** From the last core layer of one pass back to the first core layer of the next. */
function returnArrow(row: number, next: StageSpan, startX: number, regionX: number, coreX: number): RouteArrow {
  const middle = returnLine(row)
  const to = rowCentre(row + 1)
  const turn = regionX + TURN_INSET
  const tip = coreX - ARROW_GAP
  return {
    id: `return-${next.stage}`,
    direction: 'left',
    d: `M ${startX} ${rowTop(row) + ROW_HEIGHT} V ${middle - CORNER} Q ${startX} ${middle} ${startX - CORNER} ${middle} H ${turn + CORNER} Q ${turn} ${middle} ${turn} ${middle + CORNER} V ${to - CORNER} Q ${turn} ${to} ${turn + CORNER} ${to} H ${tip - ARROW_HEAD}`,
    tip: { x: tip, y: to },
    delay: STAGE_DELAY[next.stage] - ARROW_LEAD,
  }
}

export function loopLayout(available: number): LoopLayout {
  const width = Math.max(MIN_WIDTH, available)
  const cell = Math.min(MAX_CELL, (width - FIXED_WIDTH - 2 * MIN_SIDE_GAP) / CORE_LAYERS)
  const regionWidth = FIXED_WIDTH - 2 * SIDE_WIDTH + CORE_LAYERS * cell
  const sideGap = (width - 2 * SIDE_WIDTH - regionWidth) / 2
  const regionX = SIDE_WIDTH + sideGap
  const coreX = regionX + PASS_COLUMN
  const codaX = width - SIDE_WIDTH
  const blockWidth = capsuleWidth(cell)
  const blockX = (blockInPass: number): number => coreX + blockInPass * (blockWidth + BLOCK_GAP)
  const anchors: Anchors = { cell, coreX, codaX, blockX }

  const capsules = Array.from({ length: N_BLOCKS }, (_, index) => {
    const block = index + 1
    const span = stageOf(blockVisits(block)[0])
    return span.passNum === 0 ? sideCapsule(block, span, anchors) : coreCapsule(block, span, anchors)
  })
  const columns = CORE_LAYER_LIST.map((layer) => {
    const index = layer - CORE_START_LAYER
    return { layer, width: cell, x: blockX(Math.floor(index / BLOCK_SIZE)) + CAPSULE_PAD + (index % BLOCK_SIZE) * (cell + CELL_GAP) }
  })
  const passes = STAGES.filter((span) => span.passNum !== 0)
  const lastColumn = columns[columns.length - 1]
  const coreEnd = blockX(CORE_BLOCKS - 1) + blockWidth

  const between = passes.flatMap((span, row) =>
    Array.from({ length: CORE_BLOCKS - 1 }, (_, index) =>
      straight(`${span.stage}-${index}`, blockX(index) + blockWidth, blockX(index + 1), rowCentre(row), STAGE_DELAY[span.stage]),
    ),
  )
  const returns = passes.slice(1).map((next, row) => returnArrow(row, next, lastColumn.x + lastColumn.width / 2, regionX, coreX))

  return {
    width,
    capsules,
    columns,
    arrows: [entryArrow(regionX, coreX), ...between, ...returns, straight('leave', coreEnd, codaX, rowCentre(N_PASSES - 1), STAGE_DELAY.coda - ARROW_LEAD)],
    rows: passes.map((span, row) => ({ span, x: regionX + TURN_INSET + CORNER / 2, centre: rowCentre(row) })),
    returns: returns.map((arrow, row) => ({ id: arrow.id, x: (coreX + coreEnd) / 2, y: returnLine(row), delay: arrow.delay })),
    region: { x: regionX, width: regionWidth, height: ROWS_BOTTOM + REGION_BELOW },
    sides: STAGES.filter((span) => span.passNum === 0).map((span) => ({ span, x: span.stage === 'coda' ? codaX : 0, width: SIDE_WIDTH })),
  }
}

export const ROUTE_KEYS: readonly string[] = ['ArrowLeft', 'ArrowRight', 'ArrowUp', 'ArrowDown', 'Home', 'End']

/**
 * The visit an arrow key leads to. Left and right follow the route. Up and down follow the drawing:
 * the same layer on another pass inside the loop, the neighbour in an upright capsule.
 */
export function visitForKey(visit: number, key: string, enabled: readonly number[]): number | null {
  if (key === 'Home') return enabled[0] ?? null
  if (key === 'End') return enabled[enabled.length - 1] ?? null
  const info = visitInfo(visit)
  const down = info.isCore ? CORE_LAYERS : info.stage === 'coda' ? -1 : 1
  const steps: Record<string, number> = { ArrowRight: 1, ArrowLeft: -1, ArrowDown: down, ArrowUp: -down }
  const target = visit + (steps[key] ?? 0)
  if (target < 0 || target >= N_VISITS || !enabled.includes(target)) return null
  const vertical = key === 'ArrowDown' || key === 'ArrowUp'
  if (vertical && visitInfo(target).isCore !== info.isCore) return null
  return target
}
