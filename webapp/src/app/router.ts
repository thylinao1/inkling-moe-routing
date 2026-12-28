// React bindings for the hash route. State that a reader might want to share (view, visit,
// expert, prompt, filters) is kept in the URL through these hooks instead of component state.

import { useCallback, useSyncExternalStore } from 'react'
import {
  formatHash,
  parseHash,
  patchParams,
  readEnumParam,
  readIntParam,
  type ParamPatch,
  type Route,
  type RouteParams,
  type ViewId,
} from '../lib/route'

const listeners = new Set<() => void>()
/** Last params of each view, so returning to a tab restores where the reader was. */
const lastParams = new Map<ViewId, RouteParams>()

let cachedHash: string | null = null
let cachedRoute: Route = parseHash('')

function currentRoute(): Route {
  const hash = window.location.hash
  if (hash !== cachedHash) {
    cachedHash = hash
    cachedRoute = parseHash(hash)
    lastParams.set(cachedRoute.view, cachedRoute.params)
  }
  return cachedRoute
}

function notify(): void {
  for (const listener of listeners) listener()
}

function subscribe(listener: () => void): () => void {
  if (listeners.size === 0) {
    window.addEventListener('hashchange', notify)
    window.addEventListener('popstate', notify)
  }
  listeners.add(listener)
  return () => {
    listeners.delete(listener)
    if (listeners.size === 0) {
      window.removeEventListener('hashchange', notify)
      window.removeEventListener('popstate', notify)
    }
  }
}

function write(route: Route, mode: 'push' | 'replace'): void {
  const hash = formatHash(route)
  if (hash === window.location.hash) return
  if (mode === 'push') window.history.pushState(null, '', hash)
  else window.history.replaceState(null, '', hash)
  notify()
}

/**
 * Opens a view. With `params` the view starts in exactly that state (used for cross-links such
 * as "open this expert in the atlas"). Without it the view returns to its last state.
 */
export function navigate(view: ViewId, params?: ParamPatch): void {
  const next = params ? patchParams({}, params) : (lastParams.get(view) ?? {})
  write({ view, params: next }, 'push')
  window.scrollTo({ top: 0, behavior: 'instant' })
}

/** Link target for `navigate`, for use in an href so links can be opened in a new tab. */
export function hrefFor(view: ViewId, params: ParamPatch = {}): string {
  return formatHash({ view, params: patchParams({}, params) })
}

/** Merges a patch into the params of the current view without adding a history entry. */
export function setParams(patch: ParamPatch): void {
  const route = currentRoute()
  write({ view: route.view, params: patchParams(route.params, patch) }, 'replace')
}

export function useRoute(): Route {
  return useSyncExternalStore(subscribe, currentRoute)
}

/** A string param, or null when absent. */
export function useParam(key: string): [string | null, (value: string | null) => void] {
  const route = useRoute()
  const set = useCallback((value: string | null) => setParams({ [key]: value }), [key])
  return [route.params[key] ?? null, set]
}

/** A string param with a default. The default is not written to the URL. */
export function useStringParam(key: string, fallback: string): [string, (value: string) => void] {
  const route = useRoute()
  const set = useCallback((value: string) => setParams({ [key]: value === fallback ? null : value }), [key, fallback])
  return [route.params[key] ?? fallback, set]
}

/** An integer param limited to [min, max]. Invalid input gives the fallback. */
export function useIntParam(key: string, fallback: number, min: number, max: number): [number, (value: number) => void] {
  const route = useRoute()
  const set = useCallback((value: number) => setParams({ [key]: value === fallback ? null : value }), [key, fallback])
  return [readIntParam(route.params[key], fallback, min, max), set]
}

/** An optional integer param: null when absent or invalid. */
export function useOptionalIntParam(key: string, min: number, max: number): [number | null, (value: number | null) => void] {
  const route = useRoute()
  const set = useCallback((value: number | null) => setParams({ [key]: value }), [key])
  const raw = route.params[key]
  const parsed = readIntParam(raw, Number.NaN, min, max)
  return [Number.isNaN(parsed) ? null : parsed, set]
}

/** A param limited to a fixed list of values. `allowed` must be a stable (module-level) array. */
export function useEnumParam<T extends string>(key: string, allowed: readonly T[], fallback: T): [T, (value: T) => void] {
  const route = useRoute()
  const set = useCallback((value: T) => setParams({ [key]: value === fallback ? null : value }), [key, fallback])
  return [readEnumParam(route.params[key], allowed, fallback), set]
}

/** A boolean flag param, present as "1" when on. */
export function useFlagParam(key: string): [boolean, (value: boolean) => void] {
  const route = useRoute()
  const set = useCallback((value: boolean) => setParams({ [key]: value ? '1' : null }), [key])
  return [route.params[key] === '1', set]
}
