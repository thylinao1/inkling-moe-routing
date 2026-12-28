import { ALL_VISITS } from '../../lib/visits'

/** Orders (visit, value) pairs by visit. A visit without a number is null. */
export function seriesByVisit(pairs: readonly (readonly [number | undefined, number | undefined])[]): (number | null)[] {
  const byVisit = new Map(
    pairs.flatMap(([visit, value]) => (typeof visit === 'number' && typeof value === 'number' ? [[visit, value] as const] : [])),
  )
  return ALL_VISITS.map((visit) => byVisit.get(visit) ?? null)
}
