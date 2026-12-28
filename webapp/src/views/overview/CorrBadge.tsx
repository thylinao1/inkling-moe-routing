import type { JevCorrelation } from '../../data/types'
import { fmtP, fmtSigned } from '../../lib/format'
import { SCOPE_VISITS, type Scope } from './metrics'
import { Swap } from '../../ui'

export interface CorrRow {
  key: string
  /** Names the line when there is more than one. */
  label?: string
  correlation: JevCorrelation
}

interface CorrBadgeProps {
  rows: readonly CorrRow[]
  scope: Scope
  /** What is correlated, for assistive technology. */
  ariaLabel: string
  testId?: string
}

/** Spearman rho and p for the chosen scope, one line per correlated quantity. */
export function CorrBadge({ rows, scope, ariaLabel, testId }: CorrBadgeProps) {
  const all = scope === 'all48'
  return (
    <div role="group" aria-label={ariaLabel} data-testid={testId} className="rounded-md border border-slate-200 bg-white px-2.5 py-1">
      <dl>
        {rows.map(({ key, label, correlation }) => (
          <div key={key} className="flex items-baseline gap-2 text-mini whitespace-nowrap">
            {label ? <dt className="w-8 text-slate-500">{label}</dt> : null}
            <dt className="text-slate-500">rho</dt>
            <dd className="num font-semibold text-slate-900">
              <Swap id={scope}>{fmtSigned(all ? correlation.spearman_r_all48 : correlation.spearman_r_core36, 3)}</Swap>
            </dd>
            <dt className="ml-1 text-slate-500">p</dt>
            <dd className="num text-slate-700">
              <Swap id={scope}>{fmtP(all ? correlation.spearman_p_all48 : correlation.spearman_p_core36)}</Swap>
            </dd>
          </div>
        ))}
      </dl>
      <p className="text-micro whitespace-nowrap text-slate-500">
        Spearman, n ={' '}
        <Swap id={scope} className="num">
          {SCOPE_VISITS[scope]}
        </Swap>{' '}
        visits
      </p>
    </div>
  )
}
