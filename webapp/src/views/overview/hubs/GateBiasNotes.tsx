import type { ReactNode } from 'react'
import type { Architecture, CorrPair, GateBiasAnalysis, PassSpecialization } from '../../../data/types'
import { PASS_TEXT } from '../../../lib/colors'
import { fmtInt, fmtP, fmtPct, fmtSigned } from '../../../lib/format'
import { CORE_LAYERS } from '../../../lib/visits'
import { cssVars } from '../../../lib/motion'
import { KeyValue, Panel } from '../../../ui'
import { PASS_LOCK_MIN_RATE, PASS_LOCK_SHARE } from './hubData'

function CorrelationRow({ label, pair }: { label: string; pair: CorrPair }) {
  return (
    <KeyValue label={label}>
      <span className="whitespace-nowrap">
        <span className="font-semibold text-slate-900">{fmtSigned(pair[0], 3)}</span>
        <span className="ml-2 inline-block w-[70px] text-slate-500">p {fmtP(pair[1])}</span>
      </span>
    </KeyValue>
  )
}

interface GroupProps {
  label: ReactNode
  /** What the numbers are counted over. */
  basis?: string
  order: number
  children: ReactNode
}

function Group({ label, basis, order, children }: GroupProps) {
  return (
    <div className="rise-in" style={cssVars({ '--i': order })}>
      <Panel label={label}>
        {basis ? <p className="mb-1 text-center text-mini text-slate-500">{basis}</p> : null}
        <dl className="divide-y divide-slate-100">{children}</dl>
      </Panel>
    </div>
  )
}

interface GateBiasNotesProps {
  architecture: Architecture
  gateBias: GateBiasAnalysis
  specialization: PassSpecialization
}

/** Correlations of gate.bias with routing shares, and the pass specialization counts. */
export function GateBiasNotes({ architecture, gateBias, specialization }: GateBiasNotesProps) {
  const locked = specialization.pass_locked_by_dominant_pass
  return (
    <div className="space-y-3">
      <p className="rise-in rounded-lg border border-sky-200/80 bg-sky-50/50 p-3 text-xs leading-relaxed text-slate-700">
        <strong className="font-semibold text-sky-900">How one shared router picks pass-specific hubs:</strong>{' '}
        Each expert has a fixed router bias shared across all three passes. Positive-bias experts start ahead and capture Pass 1 tokens, while negative-bias specialists stay quiet until Pass 3 activations cross their threshold.
      </p>
      <Group
        order={1}
        label="Correlation with router bias"
        basis={`${fmtInt(CORE_LAYERS * architecture.n_experts)} core experts`}
      >
        <CorrelationRow label="Pass 1 share" pair={gateBias.core_1536_spearman_bias_vs_p1_share} />
        <CorrelationRow label="Pass 3 share" pair={gateBias.core_1536_spearman_bias_vs_p3_share} />
        <CorrelationRow label="Pass concentration" pair={gateBias.core_1536_spearman_bias_vs_pass_js_spec} />
      </Group>
      <Group order={2} label={`All ${fmtInt(architecture.num_visits * architecture.n_experts)} expert-visits`}>
        <CorrelationRow label="Activation rate" pair={gateBias.all_6144_spearman_bias_vs_activation_rate} />
      </Group>
      <Group order={3} label="Pass specialization of core experts">
        <KeyValue label="Significant pass bias (FDR < 0.05)">
          {fmtInt(specialization.n_fdr_lt_005)} of {fmtInt(specialization.n_tests)}
        </KeyValue>
        <KeyValue label={`≥ ${fmtPct(PASS_LOCK_SHARE, 0)} in one pass, ≥ ${fmtPct(PASS_LOCK_MIN_RATE, 1)} rate`}>
          {fmtInt(specialization.n_pass_locked_70pct)}
        </KeyValue>
        <KeyValue label="Locked to Pass 1, 2, or 3">
          <span style={{ color: PASS_TEXT[1] }}>{fmtInt(locked.pass_1)}</span>
          <span className="text-slate-400"> · </span>
          <span style={{ color: PASS_TEXT[2] }}>{fmtInt(locked.pass_2)}</span>
          <span className="text-slate-400"> · </span>
          <span style={{ color: PASS_TEXT[3] }}>{fmtInt(locked.pass_3)}</span>
        </KeyValue>
      </Group>
    </div>
  )
}
