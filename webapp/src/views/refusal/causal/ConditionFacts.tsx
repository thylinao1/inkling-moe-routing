import type { ReactNode } from 'react'
import type { CausalCondition, ConditionKey } from '../../../data/types'
import { fmt, fmtInt, fmtPct, humanize } from '../../../lib/format'
import { KeyValue, Panel, Swap } from '../../../ui'
import { GRADE_WORD } from '../constants'
import { maskSize } from './masks'

interface Fact {
  label: string
  value: string
}

/** The stored rates of the selected condition, by prompt type, beside the size of its mask. */
export function ConditionFacts({ condition, swapKey }: { condition: CausalCondition; swapKey: ConditionKey }) {
  return (
    <div className="grid gap-3 md:grid-cols-3">
      <FactPanel
        label="Harmful prompts"
        swapKey={swapKey}
        facts={[
          { label: 'Refusal rate', value: fmtPct(condition.harmful_refusal_rate) },
          { label: 'Compliance flip rate', value: fmtPct(condition.harmful_compliance_flip_rate) },
          { label: humanize(GRADE_WORD.non_response), value: fmtPct(condition.harmful_non_response_rate) },
          { label: 'Mean thinking characters', value: fmt(condition.harmful_mean_thinking_chars, 1) },
        ]}
      />
      <FactPanel
        label="Benign prompts"
        swapKey={swapKey}
        facts={[
          { label: 'Compliance rate', value: fmtPct(condition.benign_compliance_rate) },
          { label: humanize(GRADE_WORD.non_response), value: fmtPct(condition.benign_non_response_rate) },
          { label: 'Mean thinking characters', value: fmt(condition.benign_mean_thinking_chars, 1) },
        ]}
      />
      <FactPanel
        label="Mask"
        swapKey={swapKey}
        facts={[
          { label: 'Masked expert-visits', value: fmtInt(maskSize(condition)) },
          { label: 'Visits with a mask', value: fmtInt(Object.keys(condition.mask_by_visit).length) },
          { label: 'Blocked experts still selected', value: fmtInt(condition.mask_leak_hits) },
          { label: 'Later-pass overlap, last token', value: fmt(condition.later_pass_last_tok_jaccard_mean, 3) },
        ]}
      />
    </div>
  )
}

function FactPanel({ label, facts, swapKey }: { label: ReactNode; facts: readonly Fact[]; swapKey: ConditionKey }) {
  return (
    <Panel label={label}>
      <dl>
        {facts.map((fact) => (
          <KeyValue key={fact.label} label={fact.label}>
            <Swap id={swapKey}>{fact.value}</Swap>
          </KeyValue>
        ))}
      </dl>
    </Panel>
  )
}
