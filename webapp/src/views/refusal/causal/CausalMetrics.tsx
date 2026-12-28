import type { ReactNode } from 'react'
import { Meter } from '../../../charts'
import type { CausalCondition, CausalVerification } from '../../../data/types'
import { TEAL } from '../../../lib/colors'
import { fmt, fmtFraction, fmtInt, fmtP } from '../../../lib/format'
import { Stat, StatCell, StatLabel, StatStrip } from '../../../ui'
import { OPENER_CANT_HELP, OPENER_NOT_GOING } from '../constants'

function total(conditions: readonly CausalCondition[], read: (condition: CausalCondition) => number): number {
  return conditions.reduce((sum, condition) => sum + read(condition), 0)
}

export function CausalMetrics({ causal }: { causal: CausalVerification }) {
  const conditions = Object.values(causal.conditions)
  const audit = causal.audit_summary
  const shift = audit.template_shift_target_top16_vs_pooled_random3
  const cascade = audit.later_pass_cascade_summary
  const flips = Object.values(audit.genuine_harmful_compliance_flips_all_conditions).reduce((sum, count) => sum + count, 0)
  const harmful = total(conditions, (condition) => condition.harmful_records.length)
  const generations = harmful + total(conditions, (condition) => condition.benign_records.length)
  return (
    <>
      <StatStrip className="sm:grid-cols-2 lg:grid-cols-[1fr_1fr_1.35fr_1.35fr_1.45fr]">
        <StatCell>
          <Stat
            label={<StatLabel>Harmful prompts answered with genuine compliance</StatLabel>}
            value={fmtFraction(flips, harmful)}
            note="harmful generations, all conditions"
          />
        </StatCell>
        <StatCell>
          <Stat
            label={<StatLabel>Generations graded</StatLabel>}
            value={fmtInt(generations)}
            note={audit.eye_audited_all_288_generations ? 'all read by eye' : 'not all read by eye'}
          />
        </StatCell>
        <ShiftCell label={OPENER_CANT_HELP} target={shift.cant_help_target} random={shift.cant_help_pooled_rand3} p={shift.cant_help_fisher_two_sided_p} />
        <ShiftCell
          label={OPENER_NOT_GOING}
          target={shift.not_going_able_target}
          random={shift.not_going_able_pooled_rand3}
          p={shift.not_going_able_fisher_two_sided_p}
        />
        <StatCell className="sm:col-span-2 lg:col-span-1">
          <div className="text-mini font-medium text-slate-500">Later-pass expert overlap with baseline (last prompt token)</div>
          <dl className="mt-1.5">
            <CascadeRow label="L11 E53 mask" value={cascade.target_L11_E53_all3passes} />
            <CascadeRow label="Top 16 mask" value={cascade.target_top16_active} />
            <CascadeRow label="Random masks, average" value={cascade.random_freqmatch_mean} />
          </dl>
        </StatCell>
      </StatStrip>
      <dl className="mt-3 flex flex-wrap gap-x-6 gap-y-1 text-mini">
        <Check label="Blocked experts still selected">{fmtInt(total(conditions, (condition) => condition.mask_leak_hits))}</Check>
        <Check label="Routing restored exactly after the masks were cleared">{causal.restored_exact_after_clear ? 'yes' : 'no'}</Check>
        <Check label="Thinking effort">{causal.reasoning_effort}</Check>
      </dl>
    </>
  )
}

interface ShiftCellProps {
  label: string
  target: readonly [number, number]
  random: readonly [number, number]
  p: number
}

function ShiftCell({ label, target, random, p }: ShiftCellProps) {
  return (
    <StatCell>
      <Stat
        label={<StatLabel>{label}</StatLabel>}
        value={
          <>
            {fmtFraction(target[0], target[1])} <span className="font-normal text-slate-500">vs</span> {fmtFraction(random[0], random[1])}
          </>
        }
        note={
          <>
            Top 16 mask vs pooled random masks,
            <br />
            Fisher exact two-sided p = <span className="num">{fmtP(p)}</span>
          </>
        }
      />
    </StatCell>
  )
}

function CascadeRow({ label, value }: { label: string; value: number }) {
  return (
    <div className="grid grid-cols-[1fr_auto] items-baseline gap-x-3 pb-1">
      <dt className="text-mini text-slate-600">{label}</dt>
      <dd className="num text-xs font-semibold text-slate-900">{fmt(value, 3)}</dd>
      <dd className="col-span-2 mt-0.5">
        <Meter value={value} color={TEAL.fill} height={3} />
      </dd>
    </div>
  )
}

function Check({ label, children }: { label: string; children: ReactNode }) {
  return (
    <div className="flex items-baseline gap-1.5">
      <dt className="text-slate-500">{label}</dt>
      <dd className="num font-medium text-slate-800">{children}</dd>
    </div>
  )
}
