import { INK } from '../../../lib/colors'
import { cssVars } from '../../../lib/motion'
import { DIAGRAM_HEIGHT, type RouteArrow } from './loopLayout'

const STROKE = 1.15

/** The path of the token between the stages. Decoration: the route is also given as text. */
export function RouteArrows({ arrows, width }: { arrows: readonly RouteArrow[]; width: number }) {
  return (
    <svg aria-hidden width={width} height={DIAGRAM_HEIGHT} className="pointer-events-none absolute top-0 left-0">
      {arrows.map((arrow) => (
        <g key={arrow.id} className="route-draw" data-direction={arrow.direction} style={cssVars({ '--draw-delay': `${arrow.delay}ms` })}>
          <path d={arrow.d} fill="none" stroke={INK[400]} strokeWidth={STROKE} strokeLinecap="round" />
          <path d={`M ${arrow.tip.x} ${arrow.tip.y} l -7 -3.5 v 7 z`} fill={INK[400]} />
        </g>
      ))}
    </svg>
  )
}
