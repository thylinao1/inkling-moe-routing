import { scaleLinear } from 'd3-scale'
import { useMemo } from 'react'
import { Plot, type Margin } from '../../charts'
import type { AtlasVisit } from '../../data/types'
import { INK, TEAL } from '../../lib/colors'
import { expertTag, fmt, fmtInt, fmtSigned } from '../../lib/format'
import { LegendItem, Swap } from '../../ui'
import type { ExpertRow } from './model'
import { Muted, NO_NEURONS_NOTE, SlotNote, SlotPane } from './parts'

const HEIGHT = 48
const MARGIN: Margin = { top: 16, right: 6, bottom: 16, left: 6 }
const BAND_SDS = 2
/** Half the width of a centred label, in px. Closer to an edge the label is anchored to it. */
const LABEL_HALF_WIDTH = 34
/** Distance from an end of the line at which the null label leaves room for the end label. */
const END_LABEL_CLEARANCE = 80

function anchorFor(x: number, width: number): 'start' | 'middle' | 'end' {
  if (x < LABEL_HALF_WIDTH) return 'start'
  if (x > width - LABEL_HALF_WIDTH) return 'end'
  return 'middle'
}

interface CoherenceLineProps {
  expert: number
  value: number
  /** Coherence of every scored expert at this visit. */
  all: readonly number[]
  nullMean: number
  nullSd: number
}

/** Number line: the null band, every expert of the visit as a tick, and the selected expert. */
function CoherenceLine({ expert, value, all, nullMean, nullSd }: CoherenceLineProps) {
  const bandLo = nullMean - BAND_SDS * nullSd
  const bandHi = nullMean + BAND_SDS * nullSd
  const lo = Math.min(bandLo, ...all)
  const hi = Math.max(bandHi, ...all)
  const label = `Theme coherence of ${expertTag(expert)} is ${fmt(value, 3)}. Random baseline average is ${fmt(nullMean, 3)} with SD ${fmt(nullSd, 4)}.`
  return (
    <Plot height={HEIGHT} margin={MARGIN} ariaLabel={label}>
      {({ width, height }) => {
        const x = scaleLinear().domain([lo, hi]).range([0, width])
        const mid = height / 2
        const nullX = x(nullMean)
        return (
          <>
            <line x1={0} x2={width} y1={mid} y2={mid} stroke={INK[200]} strokeWidth={1} shapeRendering="crispEdges" />
            <rect x={x(bandLo)} y={0} width={x(bandHi) - x(bandLo)} height={height} rx={2} fill={INK[200]} />
            <g className="draw-x">
              {all.map((coherence, index) => (
                <line key={index} x1={x(coherence)} x2={x(coherence)} y1={mid - 4} y2={mid + 4} stroke={INK[400]} strokeWidth={1} opacity={0.45} />
              ))}
            </g>
            <line x1={nullX} x2={nullX} y1={0} y2={height} stroke={INK[600]} strokeWidth={1} />
            {/* The dot and its label glide together to the next expert. */}
            <g className="atlas-marker" style={{ transform: `translateX(${x(value)}px)` }}>
              <circle cx={0} cy={mid} r={4.5} fill={TEAL.fill} stroke="#ffffff" strokeWidth={1.5} />
              <text x={0} y={-6} textAnchor={anchorFor(x(value), width)} fontSize={10} fontWeight={600} fill={TEAL.text}>
                {expertTag(expert)} {fmt(value, 3)}
              </text>
            </g>
            <text x={nullX} y={height + 13} textAnchor={anchorFor(nullX, width)} fontSize={10} fill={INK[600]}>
              random {fmt(nullMean, 3)}
            </text>
            {nullX > END_LABEL_CLEARANCE ? (
              <text x={0} y={height + 13} fontSize={10} fill={INK[500]}>
                {fmt(lo, 3)}
              </text>
            ) : null}
            {width - nullX > END_LABEL_CLEARANCE ? (
              <text x={width} y={height + 13} textAnchor="end" fontSize={10} fill={INK[500]}>
                {fmt(hi, 3)}
              </text>
            ) : null}
          </>
        )
      }}
    </Plot>
  )
}

interface CoherenceSectionProps {
  row: ExpertRow
  rows: readonly ExpertRow[]
  record: AtlasVisit
  unitsPerExpert: number
  selection: string
  order: number
}

const HELP = 'How closely the neuron explanations inside this expert match one another, compared with random groups of neurons at the same visit.'

export function CoherenceSection({ row, rows, record, unitsPerExpert, selection, order }: CoherenceSectionProps) {
  const all = useMemo(() => rows.flatMap((entry) => (entry.coherence === null ? [] : [entry.coherence])), [rows])
  return (
    <SlotPane label="Theme coherence" help={HELP} order={order}>
      {row.coherence === null ? (
        <Muted>{NO_NEURONS_NOTE}</Muted>
      ) : (
        <>
          <p className="mb-1 text-right text-mini text-slate-500">
            z-score vs. random{' '}
            <Swap id={selection} className="num font-semibold text-slate-900">
              {fmtSigned(row.z, 1)}
            </Swap>
          </p>
          <CoherenceLine expert={row.id} value={row.coherence} all={all} nullMean={record.null_coherence_mean} nullSd={record.null_coherence_std} />
          <div className="mt-1 flex flex-wrap gap-x-4 gap-y-1">
            <LegendItem color={INK[200]} shape="square">
              Random baseline (± {BAND_SDS} SD)
            </LegendItem>
            <LegendItem color={INK[400]} shape="line">
              Other experts at this visit
            </LegendItem>
          </div>
          <SlotNote>
            A dot to the right of the grey band means this expert&apos;s <span className="num">{fmtInt(unitsPerExpert)}</span> neurons share a clearer theme than random groups (z &gt; +2). Universal hubs score negative because they fire on unrelated tokens.
          </SlotNote>
        </>
      )}
    </SlotPane>
  )
}
