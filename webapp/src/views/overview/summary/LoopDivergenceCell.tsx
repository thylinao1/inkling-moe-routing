import { Fragment } from 'react'
import type { CiStat, GlobalConvergence } from '../../../data/types'
import { PASS_TEXT, TRANSITION } from '../../../lib/colors'
import { fmt, fmtCi, fmtInt, fmtP, fmtSigned } from '../../../lib/format'
import { cssVars } from '../../../lib/motion'
import { Term } from '../../../ui'
import { SummaryCell } from './SummaryCell'

/** The axis runs between the multiples of this step that enclose both intervals. */
const AXIS_STEP = 0.05
const DOT_DELAY_MS = 160

interface Transition {
  label: string
  stat: CiStat
  color: string
  textColor: string
}

function axisDomain(rows: readonly Transition[]): [number, number] {
  const lo = Math.min(...rows.map((row) => row.stat.ci_lo))
  const hi = Math.max(...rows.map((row) => row.stat.ci_hi))
  return [Math.floor(lo / AXIS_STEP) * AXIS_STEP, Math.ceil(hi / AXIS_STEP) * AXIS_STEP]
}

/** Both mean overlaps on one axis, drawn like the axis of the hubs cell beside it. */
function OverlapAxis({ rows }: { rows: readonly Transition[] }) {
  const [lo, hi] = axisDomain(rows)
  const summary = rows.map((row) => `${row.label}: ${fmt(row.stat.mean, 3)}`).join(', ')
  return (
    <div className="flex items-center gap-2">
      <span className="num text-micro text-slate-500">{fmt(lo, 2)}</span>
      <div role="img" aria-label={`Mean top-8 Jaccard, ${summary}`} className="relative h-3 min-w-0 flex-1">
        <div className="draw-x absolute inset-x-0 top-1/2 h-px bg-slate-200" />
        {rows.map((row, index) => (
          <span
            key={row.label}
            className="cell-in absolute top-1/2 size-2 -translate-x-1/2 -translate-y-1/2 rounded-full ring-2 ring-white"
            style={{ ...cssVars({ '--draw-delay': `${(index + 1) * DOT_DELAY_MS}ms` }), left: `${((row.stat.mean - lo) / (hi - lo)) * 100}%`, background: row.color }}
          />
        ))}
      </div>
      <span className="num text-micro text-slate-500">{fmt(hi, 2)}</span>
    </div>
  )
}

export function LoopDivergenceCell({ convergence }: { convergence: GlobalConvergence }) {
  const rows: Transition[] = [
    { label: 'P1→P2', stat: convergence.jacc_p1_p2, color: TRANSITION.p12, textColor: PASS_TEXT[2] },
    { label: 'P2→P3', stat: convergence.jacc_p2_p3, color: TRANSITION.p23, textColor: PASS_TEXT[3] },
  ]
  return (
    <SummaryCell
      label="Pass-to-Pass Switching"
      value={rows.map((row, index) => (
        <Fragment key={row.label}>
          {index > 0 ? <span className="mx-1 text-sm font-normal text-slate-400">→</span> : null}
          <span style={{ color: row.textColor }}>{fmt(row.stat.mean, 3)}</span>
        </Fragment>
      ))}
      axis={<OverlapAxis rows={rows} />}
    >
      <p className="text-xs font-medium text-slate-800">Tokens switch experts more on Pass 3 than on Pass 2.</p>
      <p>
        <Term term="jaccard">Expert overlap</Term> change (P2→P3 minus P1→P2): <span className="num text-slate-700">{fmtSigned(convergence.delta_p23_minus_p12.mean, 3)}</span>, p{' '}
        <span className="num text-slate-700">{fmtP(convergence.wilcoxon_p)}</span>, <span className="num text-slate-700">{fmtInt(convergence.n_prompts)}</span> prompts
      </p>
      {rows.map((row) => (
        <p key={row.label} className="flex items-center gap-1.5 whitespace-nowrap">
          <span aria-hidden className="size-1.5 rounded-full" style={{ background: row.color }} />
          {row.label}
          <span className="num text-slate-700">{fmt(row.stat.mean, 3)}</span>
          <span className="num">{fmtCi([row.stat.ci_lo, row.stat.ci_hi], 3)}</span>
        </p>
      ))}
    </SummaryCell>
  )
}
