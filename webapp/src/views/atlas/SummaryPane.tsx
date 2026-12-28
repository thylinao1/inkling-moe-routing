import { INK } from '../../lib/colors'
import { expertTag, fmt, fmtPct, MISSING } from '../../lib/format'
import { StatCell, StatLabel, StatStrip, Swap, TintChip } from '../../ui'
import type { ExpertRow } from './model'
import { DomainMark, SlotPane } from './parts'

interface SummaryPaneProps {
  row: ExpertRow
  rows: readonly ExpertRow[]
  /** Changes with the visit and the expert shown. */
  selection: string
  medianScore: number
  topK: number
  order: number
}

interface ScoreValueProps {
  score: number | null
  /** Without a median the chip stays neutral. */
  median?: number
}

function ScoreValue({ score, median }: ScoreValueProps) {
  if (score === null) return <span className="num text-slate-500">{MISSING}</span>
  const tone = median === undefined ? 'neutral' : score >= median ? 'positive' : 'negative'
  return <TintChip tone={tone}>{fmt(score, 3)}</TintChip>
}

/** How often the expert is selected, where, and how well its neurons are explained. */
export function SummaryPane({ row, rows, selection, medianScore, topK, order }: SummaryPaneProps) {
  const rate = row.data.activation_rate
  const largest = rows.reduce((best, entry) => (entry.data.activation_rate > best.data.activation_rate ? entry : best), row)
  const maxRate = largest.data.activation_rate
  const share = maxRate > 0 ? rate / maxRate : 0
  return (
    <SlotPane label="Activation" help={`Share of corpus tokens that select this expert in the top ${topK} at this visit.`} order={order}>
      <div className="flex flex-wrap items-baseline justify-between gap-x-4 gap-y-1">
        <p className="text-slate-600">
          <Swap id={selection} className="num text-xl font-semibold tracking-[-0.03em] text-slate-900">
            {fmtPct(rate, 2)}
          </Swap>{' '}
          of tokens select this expert
        </p>
        <p className="flex items-baseline gap-2 text-slate-500">
          Top topic
          <Swap id={selection}>
            {row.domain === null ? <span className="num">{MISSING}</span> : <DomainMark domain={row.domain} className="font-medium text-slate-900" />}
          </Swap>
        </p>
      </div>
      <div aria-hidden className="mt-2 h-1 overflow-hidden rounded-full bg-slate-100">
        <div className="atlas-bar grow-x h-full w-full origin-left rounded-full" style={{ transform: `scaleX(${share})`, background: INK[700] }} />
      </div>
      <p className="mt-1 text-micro text-slate-500">
        Bar relative to the largest share at this visit,{' '}
        <Swap id={selection} className="num">
          {fmtPct(maxRate, 2)} ({expertTag(largest.id)})
        </Swap>
      </p>
      <StatStrip className="mt-2 grid-cols-3">
        <StatCell className="px-2! py-1.5!">
          <StatLabel>
            <span className="text-mini text-slate-500" title="Effective number of topics out of 6 (1 = single topic, 6 = generalist)">
              Topics used
            </span>
          </StatLabel>
          <Swap id={selection} className="num text-xs font-semibold text-slate-900">
            {fmt(row.effectiveDomains, 2)}
          </Swap>
        </StatCell>
        <StatCell className="px-2! py-1.5!">
          <StatLabel>
            <span className="text-mini text-slate-500">Positive score</span>
          </StatLabel>
          <Swap id={selection}>
            <ScoreValue score={row.data.pos_jev_mean} median={medianScore} />
          </Swap>
        </StatCell>
        <StatCell className="px-2! py-1.5!">
          <StatLabel>
            <span className="text-mini text-slate-500">Negative score</span>
          </StatLabel>
          <Swap id={selection}>
            <ScoreValue score={row.data.neg_jev_mean} />
          </Swap>
        </StatCell>
      </StatStrip>
    </SlotPane>
  )
}
