import { extent } from 'd3-array'
import { useMemo, useState, type ReactNode } from 'react'
import { RAIL_METRICS, useMeasure, visitLayout, VisitRail } from '../../charts'
import { INK, normalize, tint } from '../../lib/colors'
import { fmt, visitTag } from '../../lib/format'
import { ALL_VISITS, coordLabel } from '../../lib/visits'
import { CoordTag } from '../../ui'
import { LINE_HEIGHT, ProfileLine } from './ProfileLine'

/** "V31", or a count where several visits share the value. */
function whereAt(values: readonly (number | null)[], target: number): string {
  const visits = ALL_VISITS.filter((visit) => values[visit] === target)
  return visits.length === 1 ? visitTag(visits[0]) : `${visits.length} visits`
}

interface VisitProfileProps {
  /** One value per visit, null where the data has none. */
  values: readonly (number | null)[]
  digits: number
  /** Accessible name of the plot, such as "Mean top-8 overlap". */
  subject: string
  /** Name of the quantity beside one visit, such as "top-8 overlap". */
  quantity: string
  /** Which end of the range takes the darker cell. */
  darker: 'low' | 'high'
  /** What a darker cell means, as one sentence. */
  legend: string
  /** Places the plot and the readout of the chosen visit in the surrounding pane. */
  children: (readout: ReactNode, plot: ReactNode) => ReactNode
}

/** A quantity over the 48 visits: a line above a rail with the same x positions. */
export function VisitProfile({ values, digits, subject, quantity, darker, legend, children }: VisitProfileProps) {
  const [ref, width] = useMeasure<HTMLDivElement>()
  const [hovered, setHovered] = useState<number | null>(null)
  const [selected, setSelected] = useState<number | null>(null)
  const layout = useMemo(() => (width > 0 ? visitLayout(width, RAIL_METRICS.md) : null), [width])
  const [lo, hi] = extent(values.filter((value): value is number => value !== null))
  if (lo === undefined || hi === undefined) return null

  const active = hovered ?? selected
  const fill = (visit: number): string | null => {
    const value = values[visit]
    if (value === null) return null
    return tint(INK[700], darker === 'low' ? normalize(1 - value, 1 - hi, 1 - lo) : normalize(value, lo, hi))
  }
  const readout =
    active === null ? null : (
      <span className="inline-flex items-center gap-2">
        <CoordTag visit={active} />
        <span className="num font-semibold text-slate-900">{fmt(values[active], digits)}</span>
      </span>
    )
  const lowAt = whereAt(values, lo)
  const highAt = whereAt(values, hi)
  const plot = (
    <>
      <div ref={ref} style={{ minHeight: LINE_HEIGHT }}>
        {layout ? (
          <>
            <ProfileLine
              layout={layout}
              values={values}
              lo={lo}
              hi={hi}
              active={active}
              ariaLabel={`${subject} at each visit, from ${fmt(lo, digits)} at ${lowAt} to ${fmt(hi, digits)} at ${highAt}`}
            />
            <VisitRail
              className="mt-1"
              size="md"
              layout={layout}
              showStages
              fill={fill}
              hovered={hovered}
              onHover={setHovered}
              selected={selected}
              onSelect={(visit) => setSelected((current) => (current === visit ? null : visit))}
              ariaLabel={`${subject} by visit`}
              describe={(visit) => `${coordLabel(visit)}, ${quantity} ${fmt(values[visit], digits)}`}
            />
          </>
        ) : null}
      </div>
      <p className="mt-2 text-mini text-slate-500">
        Minimum <span className="num text-slate-700">{fmt(lo, digits)}</span> at <span className="num">{lowAt}</span>, maximum{' '}
        <span className="num text-slate-700">{fmt(hi, digits)}</span> at <span className="num">{highAt}</span>. {legend}
      </p>
    </>
  )
  return children(readout, plot)
}
