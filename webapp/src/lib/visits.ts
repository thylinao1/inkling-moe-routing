// The unrolled coordinate system of Inkling 2 Mini.
// 24 physical layers run as 48 visits: 6 prelude, 12 looped core layers x 3 passes, 6 coda.
// Visits are grouped into 8 AttnRes blocks of 6. The arithmetic here is checked against the
// per-visit metadata in the data bundle by visits.test.ts.

import type { Stage } from '../data/types'

export const N_VISITS = 48
export const BLOCK_SIZE = 6
export const N_BLOCKS = N_VISITS / BLOCK_SIZE
export const PRELUDE_LAYERS = 6
export const CORE_LAYERS = 12
export const N_PASSES = 3
export const CORE_START_LAYER = PRELUDE_LAYERS
export const CORE_END_LAYER = PRELUDE_LAYERS + CORE_LAYERS - 1
export const CODA_START_VISIT = PRELUDE_LAYERS + CORE_LAYERS * N_PASSES

export interface VisitInfo {
  visit: number
  physicalLayer: number
  /** 0 outside the loop, otherwise 1, 2 or 3. */
  passNum: 0 | 1 | 2 | 3
  stage: Stage
  /** 1 to 8. */
  unrolledBlock: number
  /** 0 to 5. */
  posInBlock: number
  isBlockStart: boolean
  isBlockEnd: boolean
  /** The last layer of each block uses full attention. */
  isFullAttention: boolean
  isCore: boolean
}

export interface StageSpan {
  stage: Stage
  label: string
  /** First and last visit, inclusive. */
  start: number
  end: number
  /** First and last physical layer, inclusive. */
  layerStart: number
  layerEnd: number
  passNum: 0 | 1 | 2 | 3
}

export const STAGES: readonly StageSpan[] = [
  { stage: 'prelude', label: 'Prelude', start: 0, end: 5, layerStart: 0, layerEnd: 5, passNum: 0 },
  { stage: 'pass_1', label: 'Pass 1', start: 6, end: 17, layerStart: 6, layerEnd: 17, passNum: 1 },
  { stage: 'pass_2', label: 'Pass 2', start: 18, end: 29, layerStart: 6, layerEnd: 17, passNum: 2 },
  { stage: 'pass_3', label: 'Pass 3', start: 30, end: 41, layerStart: 6, layerEnd: 17, passNum: 3 },
  { stage: 'coda', label: 'Coda', start: 42, end: 47, layerStart: 18, layerEnd: 23, passNum: 0 },
]

/** Visits where a new stage begins (after the prelude): 6, 18, 30, 42. */
export const STAGE_BOUNDARIES: readonly number[] = STAGES.slice(1).map((span) => span.start)

export const ALL_VISITS: readonly number[] = Array.from({ length: N_VISITS }, (_, visit) => visit)

/** Physical core layers 6 to 17. */
export const CORE_LAYER_LIST: readonly number[] = Array.from({ length: CORE_LAYERS }, (_, i) => CORE_START_LAYER + i)

export function isValidVisit(visit: number): boolean {
  return Number.isInteger(visit) && visit >= 0 && visit < N_VISITS
}

export function visitInfo(visit: number): VisitInfo {
  if (!isValidVisit(visit)) throw new RangeError(`Visit must be an integer from 0 to ${N_VISITS - 1}, got ${visit}`)
  const span = STAGES.find((candidate) => visit >= candidate.start && visit <= candidate.end) as StageSpan
  const physicalLayer = span.layerStart + (visit - span.start)
  const posInBlock = visit % BLOCK_SIZE
  return {
    visit,
    physicalLayer,
    passNum: span.passNum,
    stage: span.stage,
    unrolledBlock: Math.floor(visit / BLOCK_SIZE) + 1,
    posInBlock,
    isBlockStart: posInBlock === 0,
    isBlockEnd: posInBlock === BLOCK_SIZE - 1,
    isFullAttention: posInBlock === BLOCK_SIZE - 1,
    isCore: span.passNum !== 0,
  }
}

export function isCoreLayer(physicalLayer: number): boolean {
  return physicalLayer >= CORE_START_LAYER && physicalLayer <= CORE_END_LAYER
}

/** The three visits of a looped physical layer, one per pass. */
export function coreLayerVisits(physicalLayer: number): [number, number, number] {
  if (!isCoreLayer(physicalLayer)) {
    throw new RangeError(`Layer ${physicalLayer} is outside the loop (${CORE_START_LAYER} to ${CORE_END_LAYER})`)
  }
  return [physicalLayer, physicalLayer + CORE_LAYERS, physicalLayer + 2 * CORE_LAYERS]
}

/** Other visits that run the same weights. Empty outside the loop. */
export function siblingVisits(visit: number): number[] {
  const info = visitInfo(visit)
  if (!info.isCore) return []
  return coreLayerVisits(info.physicalLayer).filter((other) => other !== visit)
}

/** Index 0 to 11 of a core physical layer inside per-layer arrays such as core_jaccard_p1_p2. */
export function coreLayerIndex(physicalLayer: number): number {
  if (!isCoreLayer(physicalLayer)) throw new RangeError(`Layer ${physicalLayer} is outside the loop`)
  return physicalLayer - CORE_START_LAYER
}

export function stageOf(visit: number): StageSpan {
  return STAGES.find((span) => visit >= span.start && visit <= span.end) as StageSpan
}

export function stageLabel(stage: Stage): string {
  return (STAGES.find((span) => span.stage === stage) as StageSpan).label
}

/** "P3" inside the loop, "Prelude" or "Coda" outside it. */
export function passLabel(visit: number): string {
  const info = visitInfo(visit)
  return info.isCore ? `P${info.passNum}` : stageOf(visit).label
}

/** Coordinate tag in the form used across the app: "V35 · L11 · P3". */
export function coordLabel(visit: number): string {
  const info = visitInfo(visit)
  return `V${visit} · L${info.physicalLayer} · ${passLabel(visit)}`
}

export const BLOCK_POSITION_LABELS: readonly string[] = [
  'Block start',
  'Position 1',
  'Position 2',
  'Position 3',
  'Penultimate',
  'Full attention',
]

/** Visits of one unrolled block (1 to 8). */
export function blockVisits(unrolledBlock: number): number[] {
  const first = (unrolledBlock - 1) * BLOCK_SIZE
  return Array.from({ length: BLOCK_SIZE }, (_, i) => first + i)
}
