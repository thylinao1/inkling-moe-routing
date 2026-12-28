import { extent } from 'd3-array'
import { scaleLinear, type ScaleLinear } from 'd3-scale'

const DOMAIN_PADDING = 0.08

interface ScaleOptions {
  ticks?: number
  /** Start the domain at zero. */
  zero?: boolean
}

/** Vertical scale over the data range, padded and rounded like the axes of VisitChart. */
export function verticalScale(
  values: readonly (number | null)[],
  height: number,
  { ticks = 4, zero = false }: ScaleOptions = {},
): ScaleLinear<number, number> {
  const [lo, hi] = extent(values.filter((value): value is number => value !== null && Number.isFinite(value)))
  if (lo === undefined || hi === undefined) return scaleLinear().domain([0, 1]).range([height, 0])
  const span = hi - lo || Math.abs(hi) || 1
  const from = zero ? Math.min(0, lo) : lo - span * DOMAIN_PADDING
  return scaleLinear()
    .domain([from, hi + span * DOMAIN_PADDING])
    .range([height, 0])
    .nice(ticks)
}

/** Moves label positions apart so that neighbours keep `gap` px. Returns them in input order. */
export function spreadLabels(positions: readonly number[], gap: number): number[] {
  const order = positions.map((y, index) => ({ y, index })).sort((a, b) => a.y - b.y)
  const placed = order.reduce<{ y: number; index: number }[]>((done, item) => {
    const previous = done.at(-1)
    return [...done, { ...item, y: previous ? Math.max(item.y, previous.y + gap) : item.y }]
  }, [])
  return positions.map((y, index) => placed.find((item) => item.index === index)?.y ?? y)
}
