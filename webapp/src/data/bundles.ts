import { useCallback, useEffect, useState } from 'react'
import type { BundleKey, BundleMap } from './types'

const FILES: Record<BundleKey, string> = {
  overview: 'loop_overview_48visits.json',
  traces: 'showcase_token_traces.json',
  atlas: 'expert_atlas.json',
  refusal: 'refusal_diffs.json',
  parity: 'parity_and_controls.json',
}

/** Top-level keys each bundle must have. A cheap guard against a stale or partial file. */
const REQUIRED_KEYS: Record<BundleKey, string[]> = {
  overview: ['architecture', 'visits_48', 'core_layers_12', 'jev_score_correlations', 'gate_bias_analysis'],
  traces: ['corpus_traces', 'polysemy_traces', 'refusal_traces'],
  atlas: ['domains', 'anchor_visits', 'visits'],
  refusal: ['part2_analysis', 'causal_verification'],
  parity: ['part0_smoke_and_closure', 'nvfp4_h100_vs_l4_parity', 'polysemy_controls'],
}

export class BundleError extends Error {
  readonly file: string
  constructor(file: string, message: string) {
    super(message)
    this.name = 'BundleError'
    this.file = file
  }
}

const cache = new Map<BundleKey, Promise<unknown>>()

async function fetchBundle<K extends BundleKey>(key: K): Promise<BundleMap[K]> {
  const file = FILES[key]
  const url = `${import.meta.env.BASE_URL}data/${file}`
  let response: Response
  try {
    response = await fetch(url)
  } catch {
    throw new BundleError(file, `Could not reach ${file}.`)
  }
  if (!response.ok) {
    throw new BundleError(file, `${file} returned HTTP ${response.status}.`)
  }
  let parsed: unknown
  try {
    parsed = await response.json()
  } catch {
    throw new BundleError(file, `${file} is not valid JSON.`)
  }
  if (typeof parsed !== 'object' || parsed === null) {
    throw new BundleError(file, `${file} does not contain a JSON object.`)
  }
  const missing = REQUIRED_KEYS[key].filter((name) => !(name in parsed))
  if (missing.length > 0) {
    throw new BundleError(file, `${file} is missing expected fields: ${missing.join(', ')}.`)
  }
  return parsed as BundleMap[K]
}

/** Loads a bundle once and shares the result between every caller. */
export function loadBundle<K extends BundleKey>(key: K): Promise<BundleMap[K]> {
  const hit = cache.get(key)
  if (hit) return hit as Promise<BundleMap[K]>
  const pending = fetchBundle(key)
  cache.set(key, pending)
  // A failed load is not cached, so a retry fetches again.
  pending.catch(() => cache.delete(key))
  return pending
}

/** Starts a load without waiting for it, for example when a tab is hovered. */
export function preloadBundle(key: BundleKey): void {
  loadBundle(key).catch(() => undefined)
}

export type BundlesState<K extends BundleKey> =
  | { status: 'loading'; data: null; error: null; retry: () => void }
  | { status: 'error'; data: null; error: Error; retry: () => void }
  | { status: 'ready'; data: Pick<BundleMap, K>; error: null; retry: () => void }

type Settled<K extends BundleKey> =
  | { token: string; data: Pick<BundleMap, K>; error: null }
  | { token: string; data: null; error: Error }

/**
 * Loads one or more bundles. `keys` must be a stable list (declare it as a module constant).
 *
 *   const NEEDS = ['overview', 'atlas'] as const
 *   const bundles = useBundles(NEEDS)
 *   if (bundles.status !== 'ready') return <BundleStatus state={bundles} />
 *   const { overview, atlas } = bundles.data
 */
export function useBundles<K extends BundleKey>(keys: readonly K[]): BundlesState<K> {
  const [attempt, setAttempt] = useState(0)
  const token = `${keys.join('|')}#${attempt}`
  const [settled, setSettled] = useState<Settled<K> | null>(null)

  useEffect(() => {
    let cancelled = false
    Promise.all(keys.map((key) => loadBundle(key)))
      .then((values) => {
        if (cancelled) return
        const data = Object.fromEntries(keys.map((key, index) => [key, values[index]])) as unknown as Pick<BundleMap, K>
        setSettled({ token, data, error: null })
      })
      .catch((error: unknown) => {
        if (cancelled) return
        setSettled({ token, data: null, error: error instanceof Error ? error : new Error(String(error)) })
      })
    return () => {
      cancelled = true
    }
    // `token` captures both the key list and the retry attempt.
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [token])

  const retry = useCallback(() => setAttempt((value) => value + 1), [])

  if (!settled || settled.token !== token) return { status: 'loading', data: null, error: null, retry }
  if (settled.error) return { status: 'error', data: null, error: settled.error, retry }
  return { status: 'ready', data: settled.data, error: null, retry }
}
