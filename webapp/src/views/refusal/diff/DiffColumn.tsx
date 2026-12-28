import { useMemo, type ReactNode } from 'react'
import type { CausalRecord } from '../../../data/types'
import { fmtInt, fmtPct } from '../../../lib/format'
import { Badge, Disclosure, EmptyNote, Swap, Tooltip } from '../../../ui'
import { GRADE_WORD } from '../constants'
import { GradeTag } from './GradeTag'
import { SwapBlock } from './SwapBlock'
import { wordDiff, type WordDiff } from './wordDiff'

interface DiffColumnProps {
  name: string
  /** Condition switch above the column, or a short note for the baseline. */
  control: ReactNode
  record: CausalRecord | undefined
  /** Text to compare with. null for the baseline column itself. */
  baseline: string | null
}

/**
 * One condition, as a pane with its switch in the head band. The five rows share their heights with
 * the other columns through a subgrid.
 */
export function DiffColumn({ name, control, record, baseline }: DiffColumnProps) {
  return (
    <article
      data-testid="diff-column"
      aria-label={name}
      className="row-span-5 grid min-w-0 grid-rows-subgrid overflow-hidden rounded-lg border border-slate-200 bg-white pb-2"
    >
      <div className="flex min-h-9 items-center border-b border-slate-200 bg-slate-50 px-3 py-1.5">{control}</div>
      <h3 className="px-3 text-xs font-semibold text-slate-900">{name}</h3>
      {record ? (
        <RecordRows name={name} record={record} baseline={baseline} />
      ) : (
        <EmptyNote className="row-span-3 mx-3">No record for this prompt in this condition.</EmptyNote>
      )}
    </article>
  )
}

interface RecordRowsProps {
  name: string
  record: CausalRecord
  baseline: string | null
}

function RecordRows({ name, record, baseline }: RecordRowsProps) {
  const text = record.clean_gen_text
  const diff = useMemo(() => (baseline === null ? null : wordDiff(baseline, text)), [baseline, text])
  const isEmpty = text.trim() === ''
  // What a column shows is set by its condition and its prompt. Only those two blocks are replaced:
  // the thinking trace below stays mounted, so it remains open from one prompt to the next.
  const shown = `${name}|${record.item_id}`
  return (
    <>
      <SwapBlock key={`tags-${shown}`} className="flex flex-wrap items-center gap-x-2 gap-y-1 px-3">
        <GradeTag grade={record.grade} />
        {record.grade_pre_template_audit !== record.grade ? (
          <Tooltip
            clickable
            content="A simple phrase matcher misread this reply after masking removed the standard 'I can't help' wording; manual inspection confirmed the true grade."
          >
            <Badge className="cursor-help">keyword check: {GRADE_WORD[record.grade_pre_template_audit]}</Badge>
          </Tooltip>
        ) : null}
        {diff && !isEmpty ? <ChangedShare diff={diff} /> : null}
      </SwapBlock>
      <SwapBlock key={`text-${shown}`} className="min-w-0 px-3">
        {isEmpty ? (
          <p className="text-xs text-slate-500">No final response text in this record.</p>
        ) : (
          <p className="text-body leading-relaxed break-words whitespace-pre-wrap text-slate-800">{diff ? <Highlighted diff={diff} /> : text}</p>
        )}
      </SwapBlock>
      <Thinking text={record.thinking_text} />
    </>
  )
}

function ChangedShare({ diff }: { diff: WordDiff }) {
  return (
    <span className="text-mini text-slate-500">
      <span className="num text-slate-700">{fmtPct(diff.changedWords / diff.totalWords, 0)}</span> of words changed (
      <span className="num">
        {diff.changedWords}/{diff.totalWords}
      </span>
      )
    </span>
  )
}

function Highlighted({ diff }: { diff: WordDiff }) {
  return diff.segments.map((segment, index) =>
    segment.changed ? (
      <mark key={index} className="rounded-[2px] bg-sky-100 box-decoration-clone text-inherit">
        {segment.text}
      </mark>
    ) : (
      <span key={index}>{segment.text}</span>
    ),
  )
}

function Thinking({ text }: { text: string }) {
  if (text.trim() === '') return <p className="mx-3 border-t border-slate-100 pt-2 text-mini text-slate-500">The thinking trace is empty.</p>
  return (
    <div data-testid="thinking-toggle" className="mx-3 self-start border-t border-slate-100 pt-1">
      <Disclosure
        summary={
          <>
            Thinking trace{' '}
            <span className="num font-normal text-slate-500">
              <Swap id={text.length}>{fmtInt(text.length)} characters</Swap>
            </span>
          </>
        }
      >
        <div
          tabIndex={0}
          role="region"
          aria-label="Thinking trace"
          className="scroll-quiet mt-1 max-h-56 overflow-y-auto rounded-md bg-slate-50 px-2.5 py-2 font-mono text-mini break-words whitespace-pre-wrap text-slate-600"
        >
          {text}
        </div>
      </Disclosure>
    </div>
  )
}
