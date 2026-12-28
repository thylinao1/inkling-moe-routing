import { extent } from 'd3-array'
import { scaleLinear } from 'd3-scale'
import type { JevCorrelation, VisitRecord } from '../../../data/types'
import { INK, visitColor } from '../../../lib/colors'
import { fmtP, fmtSigned } from '../../../lib/format'
import { cssVars } from '../../../lib/motion'
import { Term } from '../../../ui'
import { MICRO, SummaryCell } from './SummaryCell'

const DOT_RADIUS = 1.75
const PAD = 3
/** The dots arrive around their own centre, not around the corner of the svg. */
const OWN_CENTRE = { transformBox: 'fill-box', transformOrigin: 'center' } as const

function MiniScatter({ visits }: { visits: readonly VisitRecord[] }) {
  const [xLo = 0, xHi = 1] = extent(visits, (visit) => visit.entropy_sigmoid_mean)
  const [yLo = 0, yHi = 1] = extent(visits, (visit) => visit.s3_pos_jev_mean)
  const x = scaleLinear().domain([xLo, xHi]).range([PAD, MICRO.width - PAD])
  const y = scaleLinear().domain([yLo, yHi]).range([MICRO.height - PAD, PAD])
  // Prelude and coda points are drawn first, so the looped core sits on top of them.
  const ordered = [...visits].sort((a, b) => Number(a.pass_num !== 0) - Number(b.pass_num !== 0))
  return (
    <svg
      width={MICRO.width}
      height={MICRO.height}
      role="img"
      aria-label={`Scatter of the ${visits.length} visits: routing entropy on x, mean explanation score on y, looped core coloured by pass, prelude and coda in grey`}
      className="block"
    >
      {ordered.map((visit) => (
        <circle
          key={visit.visit}
          className="cell-in"
          style={{ ...cssVars({ '--i': visit.visit }), ...OWN_CENTRE }}
          cx={x(visit.entropy_sigmoid_mean)}
          cy={y(visit.s3_pos_jev_mean)}
          r={DOT_RADIUS}
          fill={visit.pass_num === 0 ? INK[300] : visitColor(visit.visit)}
          fillOpacity={0.85}
        />
      ))}
    </svg>
  )
}

interface ScoreCorrelateCellProps {
  visits: readonly VisitRecord[]
  correlation: JevCorrelation
}

export function ScoreCorrelateCell({ visits, correlation }: ScoreCorrelateCellProps) {
  const coreCount = visits.filter((visit) => visit.pass_num !== 0).length
  return (
    <SummaryCell
      label="Explanation Score Link"
      value={fmtSigned(correlation.spearman_r_core36, 3)}
      visual={<MiniScatter visits={visits} />}
    >
      <p className="text-xs font-medium text-slate-800">More focused routing tracks clearer neuron explanations.</p>
      <p>
        Looped core (<span className="num">{coreCount}</span> visits): correlation of <Term term="entropy">routing entropy</Term> with{' '}
        <Term term="jev_score">explanation score</Term>, p <span className="num text-slate-700">{fmtP(correlation.spearman_p_core36)}</span>
      </p>
      <p>
        All <span className="num">{visits.length}</span> visits:{' '}
        <span className="num text-slate-700">{fmtSigned(correlation.spearman_r_all48, 3)}</span>, p{' '}
        <span className="num text-slate-700">{fmtP(correlation.spearman_p_all48)}</span>
      </p>
    </SummaryCell>
  )
}
