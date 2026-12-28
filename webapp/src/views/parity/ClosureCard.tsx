import { Meter } from '../../charts'
import type { Part0Smoke } from '../../data/types'
import { INK } from '../../lib/colors'
import { fmt, fmtInt, fmtPct, fmtSci } from '../../lib/format'
import { cssVars, staggerDelay } from '../../lib/motion'
import { cx, Disclosure, KeyValue, TintChip } from '../../ui'
import { Band, PaneFoot, PanelBody, PanelCard, SubLabel } from './PanelCard'

/** Delay between the meters of two rules. */
const ROW_STEP_MS = 60

interface CandidateRule {
  rule: string
  match: number
  /** The rule the model uses. */
  isModelRule: boolean
}

function RuleRow({ rule, match, isModelRule, index }: CandidateRule & { index: number }) {
  return (
    <li
      className="grid grid-cols-[10.5rem_minmax(0,1fr)_3.5rem] items-center gap-3 py-1.5"
      style={cssVars({ '--grow-delay': `calc(var(--parity-beat, 0ms) + ${staggerDelay(index, ROW_STEP_MS)}ms)` })}
    >
      <span className={cx('num text-xs', isModelRule ? 'font-semibold text-slate-900' : 'text-slate-600')}>{rule}</span>
      <Meter value={match} color={isModelRule ? INK[900] : INK[400]} height={6} />
      <TintChip tone={isModelRule ? 'positive' : 'neutral'} className="justify-self-end">
        {fmtPct(match, 1)}
      </TintChip>
    </li>
  )
}

function Environment({ smoke }: { smoke: Part0Smoke }) {
  return (
    <dl className="divide-y divide-slate-100 pl-5">
      <KeyValue label="GPU">{smoke.gpu_name}</KeyValue>
      <KeyValue label="GPU memory">{fmt(smoke.total_vram_gb, 2)} GB</KeyValue>
      {Object.entries(smoke.versions).map(([name, version]) => (
        <KeyValue key={name} label={<span className="num">{name}</span>}>
          {version}
        </KeyValue>
      ))}
    </dl>
  )
}

/** The errors of the rebuilds that reproduce the model, then of the other formulas that were tried. */
function Errors({ closure }: { closure: Part0Smoke['closure_summary'] }) {
  return (
    <>
      <dl className="-my-1 divide-y divide-slate-100">
        <KeyValue label="Router scores rebuilt from layer input">{fmtSci(closure.max_abs_err_direct_mlp_in, 3)}</KeyValue>
        <KeyValue label="Sum of the 8 expert weights vs. 8">{fmtSci(closure.max_weight_sum_err_from_8, 3)}</KeyValue>
        <KeyValue label="Expert weights rebuilt from sigmoid scores">{fmtSci(closure.max_weight_rebuild_abs_err_sigmoid, 3)}</KeyValue>
      </dl>
      <div className="mt-3 border-t border-slate-100 pt-2.5">
        <SubLabel>Alternative formulas tested</SubLabel>
        <dl className="mt-1 -mb-1 divide-y divide-slate-100">
          <KeyValue label="Router scores from RMS-normalized input">{fmt(closure.max_abs_err_normed_mlp_in, 2)}</KeyValue>
          <KeyValue label="Expert weights from softmax scores">{fmt(closure.max_weight_rebuild_abs_err_softmax, 2)}</KeyValue>
        </dl>
      </div>
    </>
  )
}

/** How the top-8 experts follow from the router logits, and how closely that rule reproduces the model. */
export function ClosureCard({ smoke }: { smoke: Part0Smoke }) {
  const closure = smoke.closure_summary
  const rules: CandidateRule[] = [
    { rule: 'sigmoid(logits) + bias', match: closure.mean_exact_top8_sigmoid_plus_bias, isModelRule: true },
    { rule: 'logits + bias', match: closure.mean_exact_top8_logits_plus_bias, isModelRule: false },
    { rule: 'logits', match: closure.mean_exact_top8_logits_no_bias, isModelRule: false },
  ]
  return (
    <PanelCard
      testId="parity-closure"
      title="Router formula check"
      subtitle="Checks the exact formula that turns router scores and shared bias into the 8 chosen experts (100% match across all 48 visits)."
    >
      <PanelBody>
        <pre className="num overflow-x-auto rounded-lg bg-sky-50/50 p-3 text-xs text-slate-800">
          <code>top-8 = top-k( sigmoid(router_logits) + gate.bias )</code>
        </pre>
      </PanelBody>
      <Band title="Exact top-8 match by candidate rule">
        <p className="text-mini text-slate-500">
          Share of cases where the rule gives the same eight experts as the model, over <span className="num">{fmtInt(smoke.smoke_prompts.length)}</span> smoke
          prompts.
        </p>
        <ul className="mt-1.5 -mb-1.5 divide-y divide-slate-100">
          {rules.map((item, index) => (
            <RuleRow key={item.rule} index={index} {...item} />
          ))}
        </ul>
      </Band>
      <Band title="Largest absolute errors">
        <Errors closure={closure} />
      </Band>
      <PaneFoot>
        <Disclosure summary="Environment">
          <Environment smoke={smoke} />
        </Disclosure>
      </PaneFoot>
    </PanelCard>
  )
}
