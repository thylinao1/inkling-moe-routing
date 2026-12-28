import { Fragment } from 'react'
import { hrefFor } from '../../../app/router'
import type { Architecture, PassSpecialization, VisitRecord } from '../../../data/types'
import { PASS, PASS_TEXT } from '../../../lib/colors'
import { fmt, fmtInt, fmtPct } from '../../../lib/format'
import { cssVars } from '../../../lib/motion'
import { Term } from '../../../ui'
import { HUB_LAYER, HUB_VISITS, PASS_LOCK_MIN_RATE, PASS_LOCK_SHARE, type HubVisit } from '../hubs/hubData'
import { CellLink, SummaryCell } from './SummaryCell'

const LABEL = 'Emergent L17 Hubs'
const LINKED_EXPERT = 124
const DOT_DELAY_MS = 160

interface PassValue extends HubVisit {
  /** Effective number of experts in use at the visit, from the marginal selection frequencies. */
  effective: number
}

/** The three passes on one axis from 0 to the number of experts in the layer. */
function ExpertAxis({ values, max }: { values: readonly PassValue[]; max: number }) {
  const summary = values.map((item) => `pass ${item.pass}: ${fmt(item.effective, 1)}`).join(', ')
  return (
    <div className="flex items-center gap-2">
      <span className="num text-micro text-slate-500">0</span>
      <div role="img" aria-label={`Effective experts at L${HUB_LAYER} out of ${max}, ${summary}`} className="relative h-3 min-w-0 flex-1">
        <div className="draw-x absolute inset-x-0 top-1/2 h-px bg-slate-200" />
        {values.map((item, index) => (
          <span
            key={item.pass}
            className="cell-in absolute top-1/2 size-2 -translate-x-1/2 -translate-y-1/2 rounded-full ring-2 ring-white"
            style={{ ...cssVars({ '--draw-delay': `${(index + 1) * DOT_DELAY_MS}ms` }), left: `${(item.effective / max) * 100}%`, background: PASS[item.pass] }}
          />
        ))}
      </div>
      <span className="num text-micro text-slate-500">{fmtInt(max)}</span>
    </div>
  )
}

interface HubsCellProps {
  visits: readonly VisitRecord[]
  architecture: Architecture
  specialization: PassSpecialization
}

export function HubsCell({ visits, architecture, specialization }: HubsCellProps) {
  const values: PassValue[] = HUB_VISITS.flatMap((hub) => {
    const stats = visits[hub.visit]
    return stats ? [{ ...hub, effective: stats.marginal_effective_experts }] : []
  })
  return (
    <SummaryCell
      label={LABEL}
      value={values.map((item, index) => (
        <Fragment key={item.pass}>
          {index > 0 ? <span className="mx-1 text-sm font-normal text-slate-400">→</span> : null}
          <span style={{ color: PASS_TEXT[item.pass] }}>{fmt(item.effective, 1)}</span>
        </Fragment>
      ))}
      axis={<ExpertAxis values={values} max={architecture.n_experts} />}
    >
      <p className="text-xs font-medium text-slate-800">Loop exit L17 forms temporary universal hubs, then opens up.</p>
      <p>
        <Term term="effE">Active experts</Term> at <span className="num">L{HUB_LAYER}</span> across Passes 1 to 3, despite{' '}
        <span className="num text-slate-700">{fmtInt(architecture.n_shared_experts)}</span> built-in shared experts
      </p>
      <p>
        <span className="num text-slate-700">{fmtInt(specialization.n_pass_locked_70pct)}</span> of{' '}
        <span className="num text-slate-700">{fmtInt(specialization.n_tests)}</span> core experts lock onto one pass (
        <span className="whitespace-nowrap">
          ≥ <span className="num">{fmtPct(PASS_LOCK_SHARE, 0)}</span>
        </span>{' '}
        in one pass,{' '}
        <span className="whitespace-nowrap">
          ≥ <span className="num">{fmtPct(PASS_LOCK_MIN_RATE, 1)}</span>
        </span>{' '}
        rate),{' '}
        <span className="num text-slate-700">{fmtInt(specialization.pass_locked_by_dominant_pass.pass_3)}</span> on Pass 3
      </p>
      <p>
        <CellLink href={hrefFor('atlas', { visit: HUB_LAYER, expert: LINKED_EXPERT })}>
          <span className="num">E{LINKED_EXPERT}</span> in the expert atlas
        </CellLink>
      </p>
    </SummaryCell>
  )
}
