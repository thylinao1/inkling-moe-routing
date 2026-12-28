// URL state of the token routing view, resolved against the loaded traces.

import { useMemo } from 'react'
import { setParams, useEnumParam, useIntParam, useOptionalIntParam, useParam } from '../../app/router'
import type { AnyTrace, TokenTraces } from '../../data/types'
import { CORE_END_LAYER, CORE_START_LAYER } from '../../lib/visits'
import { HEAT_KEYS, HEAT_LAYERS, heatDomain, heatValues, hottestToken, MEAN_LAYER, type HeatDomain, type HeatKey } from './heat'
import { buildGroups, markedToken, TRACE_SETS, type PromptGroup, type PromptGroups, type Side, type TraceSet } from './model'

export const STAGE_MODES = ['loop', 'prelude', 'coda'] as const
export type StageMode = (typeof STAGE_MODES)[number]

const DEFAULT_LAYER = 11
/** Upper bound for parsing `tok`. The value is then clamped to the length of the trace. */
const MAX_TOKEN_PARAM = 1_000_000

export interface TokenState {
  set: TraceSet
  groups: PromptGroups
  group: PromptGroup
  side: Side
  trace: AnyTrace
  token: number
  heat: HeatKey
  /** null means the mean over the looped layers. */
  heatLayer: number | null
  /** Heat values per trace of the group. */
  heatLists: readonly (readonly (number | null)[])[]
  domain: HeatDomain | null
}

function resolveSide(raw: string | null, token: number | null, set: TraceSet, group: PromptGroup): Side {
  if (group.traces.length < 2) return 0
  if (raw === '0' || raw === '1') return raw === '1' ? 1 : 0
  return token === null && set === 'refusal' ? 1 : 0
}

export function selectSet(set: TraceSet): void {
  setParams({ set: set === 'corpus' ? null : set, prompt: null, side: null, tok: null })
}

export function selectPrompt(key: string): void {
  setParams({ prompt: key, side: null, tok: null })
}

export function selectToken(side: Side, token: number): void {
  setParams({ side: side === 0 ? null : side, tok: token })
}

export function selectLayer(layer: number): void {
  setParams({ layer: layer === DEFAULT_LAYER ? null : layer, stage: null })
}

export function selectStage(stage: StageMode): void {
  setParams({ stage: stage === 'loop' ? null : stage })
}

export function useInspectorParams(): { layer: number; stage: StageMode } {
  const [layer] = useIntParam('layer', DEFAULT_LAYER, CORE_START_LAYER, CORE_END_LAYER)
  const [stage] = useEnumParam('stage', STAGE_MODES, 'loop')
  return { layer, stage }
}

/** null when the bundle holds no prompt for the chosen set. */
export function useTokenState(data: TokenTraces): TokenState | null {
  const [set] = useEnumParam('set', TRACE_SETS, 'corpus')
  const [prompt] = useParam('prompt')
  const [sideParam] = useParam('side')
  const [tokenParam] = useOptionalIntParam('tok', 0, MAX_TOKEN_PARAM)
  const [heat] = useEnumParam('heat', HEAT_KEYS, 'entropy')
  const [layerParam] = useEnumParam('hlayer', HEAT_LAYERS, MEAN_LAYER)
  const heatLayer = layerParam === MEAN_LAYER ? null : Number(layerParam)

  const groups = useMemo(() => buildGroups(data), [data])
  const options = groups[set]
  const group: PromptGroup | undefined = options.find((option) => option.key === prompt) ?? options[0]
  const heatLists = useMemo(() => (group ? group.traces.map((trace) => heatValues(trace, heat, heatLayer)) : []), [group, heat, heatLayer])
  const domain = useMemo(() => heatDomain(heatLists), [heatLists])
  if (!group) return null

  const side = resolveSide(sideParam, tokenParam, set, group)
  const trace = group.traces[side]
  // Without a token in the URL: the marked token of a pair, else the token with the highest mean
  // routing entropy. A fixed measure, so recolouring the ribbon does not move the selection.
  const wanted = tokenParam ?? markedToken(trace) ?? hottestToken(heatValues(trace, 'entropy', null))
  const token = Math.min(wanted, trace.tokens.length - 1)
  return { set, groups, group, side, trace, token, heat, heatLayer, heatLists, domain }
}
