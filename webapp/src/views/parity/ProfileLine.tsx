import { scaleLinear } from 'd3-scale'
import { pathThrough, type VisitLayout } from '../../charts'
import { INK } from '../../lib/colors'
import { lastInputWasKeyboard } from '../../lib/motion'

export const LINE_HEIGHT = 44
const LINE_PAD = 4

interface ProfileLineProps {
  layout: VisitLayout
  values: readonly (number | null)[]
  lo: number
  hi: number
  active: number | null
  ariaLabel: string
}

/** A line over the 48 visits, with its lowest and highest points marked. */
export function ProfileLine({ layout, values, lo, hi, active, ariaLabel }: ProfileLineProps) {
  const y = scaleLinear()
    .domain(hi > lo ? [lo, hi] : [lo - 1, hi + 1])
    .range([LINE_HEIGHT - LINE_PAD, LINE_PAD])
  const path = pathThrough(values.map((value, visit) => [layout.cells[visit].cx, value === null ? null : y(value)] as const))
  const ends = [...new Set([values.indexOf(lo), values.indexOf(hi)])].filter((visit) => visit >= 0)
  const activeValue = active === null ? null : values[active]
  const instant = lastInputWasKeyboard()
  return (
    <svg width={layout.width} height={LINE_HEIGHT} role="img" aria-label={ariaLabel} className="block overflow-visible">
      {layout.boundaries.map((boundary) => (
        <line key={boundary.visit} x1={boundary.x} x2={boundary.x} y1={0} y2={LINE_HEIGHT} stroke={INK[200]} shapeRendering="crispEdges" />
      ))}
      <g className="draw-x">
        <path d={path} fill="none" stroke={INK[700]} strokeWidth={1.25} strokeLinejoin="round" strokeLinecap="round" />
        {ends.map((visit) => (
          <circle key={visit} cx={layout.cells[visit].cx} cy={y(values[visit] ?? lo)} r={2.25} fill="#ffffff" stroke={INK[700]} strokeWidth={1.25} />
        ))}
      </g>
      {active !== null && activeValue !== null ? (
        <g className="glide" data-instant={instant} style={{ transform: `translate(${layout.cells[active].cx}px, 0px)` }}>
          <line x1={0} x2={0} y1={0} y2={LINE_HEIGHT} stroke={INK[400]} strokeDasharray="2 2" />
          <circle className="glide" data-instant={instant} r={3} fill={INK[900]} stroke="#ffffff" strokeWidth={1} style={{ transform: `translate(0px, ${y(activeValue)}px)` }} />
        </g>
      ) : null}
    </svg>
  )
}
