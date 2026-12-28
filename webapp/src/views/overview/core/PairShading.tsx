import type { ScaleLinear } from 'd3-scale'
import type { LayerLayout } from './layerLayout'

const SHADE_OPACITY = 0.12

interface ShadedLine {
  color: string
  values: readonly number[]
}

/** Both lines at one layer, in px. A smaller y is a higher value. */
interface Station {
  x: number
  first: number
  second: number
}

interface Piece {
  points: string
  color: string
}

const corners = (points: readonly (readonly [number, number])[]): string => points.map(([x, y]) => `${x},${y}`).join(' ')

/** The area between the two lines over one segment, split where they cross. */
function segmentPieces(from: Station, to: Station, firstColor: string, secondColor: string): Piece[] {
  const before = from.second - from.first
  const after = to.second - to.first
  const colorFor = (lead: number): string => (lead > 0 ? firstColor : secondColor)
  if (before * after >= 0) {
    const points = corners([[from.x, from.first], [to.x, to.first], [to.x, to.second], [from.x, from.second]])
    return [{ points, color: colorFor(before + after) }]
  }
  const share = before / (before - after)
  const crossing = [from.x + share * (to.x - from.x), from.first + share * (to.first - from.first)] as const
  return [
    { points: corners([[from.x, from.first], crossing, [from.x, from.second]]), color: colorFor(before) },
    { points: corners([crossing, [to.x, to.first], [to.x, to.second]]), color: colorFor(after) },
  ]
}

interface PairShadingProps {
  layout: LayerLayout
  scale: ScaleLinear<number, number>
  first: ShadedLine
  second: ShadedLine
}

/** Fill between two lines over the core layers, in the colour of whichever is higher. Static. */
export function PairShading({ layout, scale, first, second }: PairShadingProps) {
  const stations = layout.columns.map((column): Station => ({
    x: column.cx,
    first: scale(first.values[column.index]),
    second: scale(second.values[column.index]),
  }))
  const pieces = stations.slice(1).flatMap((to, index) => segmentPieces(stations[index], to, first.color, second.color))
  return (
    <g aria-hidden opacity={SHADE_OPACITY}>
      {pieces.map((piece) => (
        <polygon key={piece.points} points={piece.points} fill={piece.color} />
      ))}
    </g>
  )
}
