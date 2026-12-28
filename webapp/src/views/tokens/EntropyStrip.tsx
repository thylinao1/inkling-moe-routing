import { extent } from 'd3-array'
import { scaleLinear } from 'd3-scale'
import { useMemo, useState } from 'react'
import { pathThrough, RAIL_METRICS, useMeasure, VisitRail, visitLayout } from '../../charts'
import type { AnyTrace } from '../../data/types'
import { INK, normalize, TEAL, tint } from '../../lib/colors'
import { fmt } from '../../lib/format'
import { cssVars, lastInputWasKeyboard, revealState, useInView } from '../../lib/motion'
import { ALL_VISITS, coordLabel } from '../../lib/visits'
import { BandHeader, CoordTag } from '../../ui'
import { Swapped, useSettled } from './motion'

const LINE_HEIGHT = 52
/** Room above the line for the value labels of the highlighted visits. */
const LABEL_ROOM = 14
const LINE_PAD = 3
const STRIP_HEIGHT = LABEL_ROOM + LINE_HEIGHT
const MAX_TINT = 0.6
const AREA_OPACITY = 0.07
/** The markers wait until the line has been drawn about as far as their visit. */
const MARKER_DELAY = '300ms'

interface MarkerProps {
  visit: number
  x: number
  y: number
  /** Value printed above the marker, or null. */
  label: string | null
  settled: boolean
}

/** A highlighted visit on the line. It glides to its new place when the token or the layer changes. */
function Marker({ visit, x, y, label, settled }: MarkerProps) {
  // Fixed at mount: a marker that appears after the first view only fades in.
  const [entrance] = useState(settled ? 'fade-in' : 'cell-in')
  return (
    <g className="tok-mark" style={{ transform: `translate(${x}px, ${y}px)` }}>
      <g className={entrance} style={cssVars({ '--i': visit, '--draw-delay': MARKER_DELAY })}>
        <circle r={3} fill={TEAL.fill} stroke="#ffffff" strokeWidth={1.25} />
        {label === null ? null : (
          <text y={-6} textAnchor="middle" fontSize={10} fontWeight={600} fill={TEAL.text} stroke="#ffffff" strokeWidth={3} paintOrder="stroke">
            {label}
          </text>
        )}
      </g>
    </g>
  )
}

interface EntropyStripProps {
  trace: AnyTrace
  token: number
  highlight: readonly number[]
  /** Print the value above each highlighted visit. Only for visits that are far apart. */
  labelled: boolean
  onSelect: (visit: number) => void
}

/** Entropy of one token at the 48 visits: a line that shares its x geometry with the rail below. */
export function EntropyStrip({ trace, token, highlight, labelled, onSelect }: EntropyStripProps) {
  const [ref, width] = useMeasure<HTMLDivElement>()
  const [viewRef, seen] = useInView<HTMLDivElement>()
  const settled = useSettled(`${trace.id}:${token}:${highlight.join()}`, seen)
  const [hovered, setHovered] = useState<number | null>(null)
  const layout = useMemo(() => (width > 0 ? visitLayout(width, RAIL_METRICS.md) : null), [width])
  const values = useMemo(() => ALL_VISITS.map((visit) => trace.entropy_sigmoid[visit][token]), [trace, token])
  const [lo = 0, hi = 0] = extent(values)
  const y = scaleLinear()
    .domain(lo === hi ? [lo - 1, hi + 1] : [lo, hi])
    .range([STRIP_HEIGHT - LINE_PAD, LABEL_ROOM + LINE_PAD])
  const line = layout ? pathThrough(layout.cells.map((cell) => [cell.cx, y(values[cell.visit])] as const)) : ''
  const instant = lastInputWasKeyboard()

  const readout =
    hovered === null ? (
      <Swapped id={`${trace.id}:${token}`}>
        {fmt(lo, 2)} to {fmt(hi, 2)} nats
      </Swapped>
    ) : (
      <span>
        <CoordTag visit={hovered} /> <span className="ml-1.5 font-bold text-teal-700">{fmt(values[hovered], 2)}</span> nats
      </span>
    )

  return (
    <div
      ref={viewRef}
      data-reveal={revealState(seen && layout !== null)}
      data-settled={settled}
      data-instant={instant}
      className="mt-4 overflow-hidden rounded-lg border border-slate-200 bg-white"
    >
      <BandHeader aside={readout}>Routing entropy of this token across 48 visits (click any visit to jump)</BandHeader>
      <div className="px-3 pt-2 pb-3">
        <div ref={ref} className="w-full">
          {layout ? (
            <>
              <svg
                width={layout.width}
                height={STRIP_HEIGHT}
                role="img"
                aria-label={`Routing entropy of token ${token} at the 48 visits, from ${fmt(lo, 2)} to ${fmt(hi, 2)} nats`}
                className="block overflow-visible"
              >
                {layout.boundaries.map((boundary) => (
                  <line key={boundary.visit} x1={boundary.x} x2={boundary.x} y1={LABEL_ROOM} y2={STRIP_HEIGHT} stroke={INK[200]} strokeWidth={1} strokeDasharray="2 3" />
                ))}
                {hovered === null ? null : (
                  <g className="glide fade-in" data-instant={instant} style={{ transform: `translateX(${layout.cells[hovered].cx}px)` }}>
                    <line y1={LABEL_ROOM} y2={STRIP_HEIGHT} stroke={INK[300]} strokeWidth={1} />
                  </g>
                )}
                <g className="draw-x">
                  <path
                    d={`${line}L${layout.cells[layout.cells.length - 1].cx},${STRIP_HEIGHT}L${layout.cells[0].cx},${STRIP_HEIGHT}Z`}
                    fill={TEAL.fill}
                    opacity={AREA_OPACITY}
                    className="chart-morph"
                  />
                  <path d={line} fill="none" stroke={TEAL.fill} strokeWidth={1.5} strokeLinejoin="round" strokeLinecap="round" className="chart-morph" />
                </g>
                {highlight.map((visit, index) => (
                  <Marker
                    // The three passes of a layer keep their markers, which glide from layer to layer.
                    key={labelled ? `pass-${index}` : `visit-${visit}`}
                    visit={visit}
                    x={layout.cells[visit].cx}
                    y={y(values[visit])}
                    label={labelled ? fmt(values[visit], 2) : null}
                    settled={settled}
                  />
                ))}
                {hovered === null ? null : (
                  <g className="glide" data-instant={instant} style={{ transform: `translate(${layout.cells[hovered].cx}px, ${y(values[hovered])}px)` }}>
                    <circle className="fade-in" r={3.5} fill="#ffffff" stroke={TEAL.fill} strokeWidth={1.5} />
                  </g>
                )}
              </svg>
              <VisitRail
                size="md"
                layout={layout}
                showStages
                ariaLabel="Visits of the model, coloured by the routing entropy of the token"
                describe={(visit) => `${coordLabel(visit)}, entropy ${fmt(values[visit], 2)}`}
                fill={(visit) => tint(TEAL.fill, normalize(values[visit], lo, hi) * MAX_TINT)}
                highlight={highlight}
                hovered={hovered}
                onHover={setHovered}
                onSelect={onSelect}
              />
            </>
          ) : (
            <div style={{ height: STRIP_HEIGHT }} />
          )}
        </div>
      </div>
    </div>
  )
}
