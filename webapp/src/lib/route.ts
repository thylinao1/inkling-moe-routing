// URL hash routing. The hash carries the active view and its state, so any state can be shared
// as a link:  #/atlas?visit=35&expert=53
// Pure parsing and formatting live here. The React bindings are in src/app/router.ts.

export const VIEW_IDS = ['overview', 'tokens', 'atlas', 'refusal'] as const
export type ViewId = (typeof VIEW_IDS)[number]

export type RouteParams = Readonly<Record<string, string>>

export interface Route {
  view: ViewId
  params: RouteParams
}

export const DEFAULT_VIEW: ViewId = 'overview'

export function isViewId(value: string): value is ViewId {
  return (VIEW_IDS as readonly string[]).includes(value)
}

/** Parses a location hash. Unknown views fall back to the overview. */
export function parseHash(hash: string): Route {
  const raw = hash.replace(/^#\/?/, '')
  const queryStart = raw.indexOf('?')
  const path = queryStart === -1 ? raw : raw.slice(0, queryStart)
  const query = queryStart === -1 ? '' : raw.slice(queryStart + 1)
  const view = isViewId(path) ? path : DEFAULT_VIEW
  const params: Record<string, string> = {}
  for (const [key, value] of new URLSearchParams(query)) {
    if (key !== '' && value !== '') params[key] = value
  }
  return { view, params }
}

/** Formats a route as a hash. Keys are sorted so equal states give equal links. */
export function formatHash(route: Route): string {
  const query = new URLSearchParams()
  for (const key of Object.keys(route.params).sort()) {
    const value = route.params[key]
    if (value !== '') query.set(key, value)
  }
  const text = query.toString()
  return `#/${route.view}${text ? `?${text}` : ''}`
}

export type ParamPatch = Record<string, string | number | null | undefined>

/** Returns new params with the patch applied. null or undefined removes a key. */
export function patchParams(params: RouteParams, patch: ParamPatch): RouteParams {
  const next: Record<string, string> = { ...params }
  for (const [key, value] of Object.entries(patch)) {
    if (value === null || value === undefined || value === '') delete next[key]
    else next[key] = String(value)
  }
  return next
}

/** Reads an integer param. Anything that is not a whole number inside [min, max] gives the fallback. */
export function readIntParam(value: string | undefined, fallback: number, min: number, max: number): number {
  if (value === undefined || !/^-?\d+$/.test(value)) return fallback
  const parsed = Number(value)
  return parsed >= min && parsed <= max ? parsed : fallback
}

/** Reads a param restricted to a fixed list of values. */
export function readEnumParam<T extends string>(value: string | undefined, allowed: readonly T[], fallback: T): T {
  return value !== undefined && (allowed as readonly string[]).includes(value) ? (value as T) : fallback
}
