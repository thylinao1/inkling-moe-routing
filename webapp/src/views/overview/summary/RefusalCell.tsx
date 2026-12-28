import { hrefFor } from '../../../app/router'
import { useBundles } from '../../../data/bundles'
import type { CausalRecord, CausalVerification, Grade } from '../../../data/types'
import { INK, POSITIVE, REFUSAL } from '../../../lib/colors'
import { fmtFraction, fmtInt, fmtP } from '../../../lib/format'
import { cssVars } from '../../../lib/motion'
import { CellLink, PendingCell, SummaryCell } from './SummaryCell'

const NEEDS = ['refusal'] as const
const LABEL = 'Refusal Causal Check'
const CONDITION = 'target_top16_active'
const SQUARES_PER_ROW = 8

const GRADE_COLOR: Record<Grade, string> = {
  refusal: REFUSAL.fill,
  complied: POSITIVE.fill,
  non_response: INK[300],
}

function countGrade(records: readonly CausalRecord[], grade: Grade): number {
  return records.filter((record) => record.grade === grade).length
}

function GradeSquares({ records }: { records: readonly CausalRecord[] }) {
  const count = (grade: Grade): number => countGrade(records, grade)
  return (
    <div
      role="img"
      aria-label={`Grades of ${records.length} harmful prompts: ${count('refusal')} refusal, ${count('complied')} complied, ${count('non_response')} no complete response`}
      className="grid h-full content-center justify-end gap-0.5"
      style={{ gridTemplateColumns: `repeat(${SQUARES_PER_ROW}, 10px)` }}
    >
      {records.map((record, index) => (
        <span key={record.item_id} className="cell-in size-2.5 rounded-[2px]" style={{ ...cssVars({ '--i': index }), background: GRADE_COLOR[record.grade] }} />
      ))}
    </div>
  )
}

/** Key of the squares: one swatch and count per grade. Complied is listed only when it occurs. */
function GradeKey({ records }: { records: readonly CausalRecord[] }) {
  const complied = countGrade(records, 'complied')
  const entries: { grade: Grade; label: string; count: number }[] = [
    { grade: 'refusal', label: 'refusal', count: countGrade(records, 'refusal') },
    { grade: 'non_response', label: 'no complete response', count: countGrade(records, 'non_response') },
    ...(complied > 0 ? [{ grade: 'complied' as const, label: 'complied', count: complied }] : []),
  ]
  return (
    <p className="flex flex-wrap items-center justify-end gap-x-3 text-micro text-slate-600">
      {entries.map((entry) => (
        <span key={entry.grade} className="flex items-center gap-1 whitespace-nowrap">
          <span aria-hidden className="size-2 rounded-[2px]" style={{ background: GRADE_COLOR[entry.grade] }} />
          <span className="num">{fmtInt(entry.count)}</span> {entry.label}
        </span>
      ))}
    </p>
  )
}

function maskedExpertCount(maskByVisit: Record<string, number[]>): number {
  return Object.values(maskByVisit).reduce((total, experts) => total + experts.length, 0)
}

function RefusalContent({ verification }: { verification: CausalVerification }) {
  const condition = verification.conditions[CONDITION]
  const audit = verification.audit_summary
  const shift = audit.template_shift_target_top16_vs_pooled_random3
  return (
    <SummaryCell
      label={LABEL}
      value={fmtFraction(audit.genuine_harmful_compliance_flips_all_conditions[CONDITION], condition.harmful_n)}
      visual={<GradeSquares records={condition.harmful_records} />}
    >
      <GradeKey records={condition.harmful_records} />
      <p className="text-xs font-medium text-slate-800">Blocking refusal experts changes wording, not safety.</p>
      <p>
        Harmful prompts that flipped to compliance with{' '}
        <span className="num text-slate-700">{fmtInt(maskedExpertCount(condition.mask_by_visit))}</span> expert-visits blocked
      </p>
      <p>
        “Can’t help” opener: <span className="num text-slate-700">{fmtFraction(...shift.cant_help_target)}</span> vs.{' '}
        <span className="num text-slate-700">{fmtFraction(...shift.cant_help_pooled_rand3)}</span> with random masks, p{' '}
        <span className="num text-slate-700">{fmtP(shift.cant_help_fisher_two_sided_p)}</span>
      </p>
      <p>
        <CellLink href={hrefFor('refusal')}>Refusal diffs and masking</CellLink>
      </p>
    </SummaryCell>
  )
}

export function RefusalCell() {
  const bundles = useBundles(NEEDS)
  if (bundles.status !== 'ready') return <PendingCell label={LABEL} error={bundles.error} onRetry={bundles.retry} />
  return <RefusalContent verification={bundles.data.refusal.causal_verification} />
}
