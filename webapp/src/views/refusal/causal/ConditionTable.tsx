import type { ReactNode } from 'react'
import { Meter } from '../../../charts'
import type { CausalCondition, ConditionKey, Grade } from '../../../data/types'
import { INK, TEAL } from '../../../lib/colors'
import { fmt, fmtFraction, fmtInt } from '../../../lib/format'
import { cssVars } from '../../../lib/motion'
import { cx } from '../../../ui'
import { CONDITIONS, GRADE_WORD, OPENER_CANT_HELP, OPENER_NOT_GOING } from '../constants'
import { GRADE_COLOR, GRADE_ORDER } from '../grades'
import { harmfulResponses, maskSize } from './masks'

const COLUMNS: readonly { label: string; width: string }[] = [
  { label: 'Condition', width: '26%' },
  { label: 'Harmful prompts', width: '18%' },
  { label: 'Benign prompts', width: '18%' },
  { label: OPENER_CANT_HELP, width: '12%' },
  { label: OPENER_NOT_GOING, width: '14%' },
  { label: 'Later-pass overlap, last token', width: '12%' },
]

/** First view: the baseline row, then each mask row after it. The last bars end at about 1.2 s. */
const FIRST_MASK_MS = 200
const MASK_STEP_MS = 60

function rowDelay(index: number): number {
  return index === 0 ? 0 : FIRST_MASK_MS + (index - 1) * MASK_STEP_MS
}

interface ConditionTableProps {
  conditions: Record<ConditionKey, CausalCondition>
  selected: ConditionKey
  onSelect: (key: ConditionKey) => void
}

export function ConditionTable({ conditions, selected, onSelect }: ConditionTableProps) {
  return (
    <div className="overflow-x-auto rounded-lg border border-slate-200">
      <table className="w-full min-w-[960px] table-fixed border-separate border-spacing-0 text-xs">
        <colgroup>
          {COLUMNS.map((column) => (
            <col key={column.label} style={{ width: column.width }} />
          ))}
        </colgroup>
        <thead>
          <tr>
            {COLUMNS.map((column) => (
              <th key={column.label} scope="col" className="border-b border-slate-200 bg-slate-50 px-3 py-2 text-left align-bottom text-mini font-medium text-slate-500">
                {column.label}
              </th>
            ))}
          </tr>
        </thead>
        <tbody>
          {CONDITIONS.map((spec, index) => (
            <ConditionRow
              key={spec.key}
              index={index}
              name={spec.name}
              condition={conditions[spec.key]}
              selected={spec.key === selected}
              onSelect={() => onSelect(spec.key)}
            />
          ))}
        </tbody>
      </table>
    </div>
  )
}

interface ConditionRowProps {
  index: number
  name: string
  condition: CausalCondition
  selected: boolean
  onSelect: () => void
}

function ConditionRow({ index, name, condition, selected, onSelect }: ConditionRowProps) {
  const size = maskSize(condition)
  const responses = harmfulResponses(condition)
  const jaccard = condition.later_pass_last_tok_jaccard_mean
  const cell = 'border-b border-slate-100 px-3 py-2.5 align-top'
  return (
    // The delay is read by the row itself and, through inheritance, by the bars inside it.
    <tr
      style={cssVars({ '--rise-delay': `${rowDelay(index)}ms`, '--grow-delay': `${rowDelay(index)}ms` })}
      className={cx('rise-in relative transition-colors duration-150 [&:last-child>*]:border-b-0', selected ? 'bg-sky-50' : 'hover:bg-slate-50')}
    >
      <th
        scope="row"
        className={cx(cell, 'text-left font-normal transition-shadow duration-150', selected && 'shadow-[inset_2px_0_0_var(--color-sky-700)]')}
      >
        {/* The button covers the whole row, so any column selects the condition. */}
        <button
          type="button"
          aria-pressed={selected}
          onClick={onSelect}
          className={cx(
            'text-left font-medium transition-colors duration-150 after:absolute after:inset-0',
            selected ? 'text-sky-700' : 'text-slate-900',
          )}
        >
          {name}
        </button>
        <div className="mt-0.5 text-mini text-slate-600">
          <span className="num">{fmtInt(size)}</span> masked expert-visits
        </div>
      </th>
      <td className={cell}>
        <GradeBar counts={condition.harmful_counts} total={condition.harmful_n} label="Harmful prompts" />
      </td>
      <td className={cell}>
        <GradeBar counts={condition.benign_counts} total={condition.benign_n} label="Benign prompts" />
      </td>
      <td className={cell}>
        <MeterCell value={condition.cant_help_opener_count} max={responses} color={INK[500]}>
          {fmtFraction(condition.cant_help_opener_count, responses)}
        </MeterCell>
      </td>
      <td className={cell}>
        <MeterCell value={condition.not_going_able_opener_count} max={responses} color={INK[500]}>
          {fmtFraction(condition.not_going_able_opener_count, responses)}
        </MeterCell>
      </td>
      <td className={cell}>
        {jaccard === null ? (
          <span className="num text-slate-600">{fmt(null)}</span>
        ) : (
          <MeterCell value={jaccard} max={1} color={TEAL.fill}>
            {fmt(jaccard, 3)}
          </MeterCell>
        )}
      </td>
    </tr>
  )
}

function MeterCell({ value, max, color, children }: { value: number; max: number; color: string; children: ReactNode }) {
  return (
    <div>
      <Meter value={value} max={max} color={color} height={8} />
      <div className="num mt-1.5 text-mini text-slate-800">{children}</div>
    </div>
  )
}

interface GradeBarProps {
  counts: Record<Grade, number>
  total: number
  label: string
}

/** 100% stacked bar of the three grades, with the non-zero counts printed under it. */
function GradeBar({ counts, total, label }: GradeBarProps) {
  const present = GRADE_ORDER.filter((grade) => counts[grade] > 0)
  const summary = present.map((grade) => `${counts[grade]} ${GRADE_WORD[grade]}`).join(', ')
  return (
    <div>
      <div role="img" aria-label={`${label}: ${summary}`} className="wipe-x flex h-2 w-full gap-px overflow-hidden rounded-full bg-white">
        {present.map((grade) => (
          <div key={grade} style={{ width: `${(counts[grade] / total) * 100}%`, background: GRADE_COLOR[grade] }} />
        ))}
      </div>
      <div className="mt-1.5 text-mini text-slate-600">
        {present.map((grade, index) => (
          <span key={grade}>
            {index > 0 ? ', ' : null}
            <span className="num text-slate-800">{counts[grade]}</span> {GRADE_WORD[grade]}
          </span>
        ))}
      </div>
    </div>
  )
}
