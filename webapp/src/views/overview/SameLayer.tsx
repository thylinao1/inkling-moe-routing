import { fmt } from '../../lib/format'
import { coreLayerVisits, visitInfo } from '../../lib/visits'
import { cx, PassDot, TintChip } from '../../ui'

interface ScoreChipProps {
  score: number
  scoreMedian: number
}

/** Mean explanation score of a visit: emerald from the median up, red below it. */
export function ScoreChip({ score, scoreMedian }: ScoreChipProps) {
  return <TintChip tone={score >= scoreMedian ? 'positive' : 'negative'}>{fmt(score, 3)}</TintChip>
}

interface SameLayerProps {
  visit: number
  /** Mean explanation score per visit. */
  scores: readonly number[]
  scoreMedian: number
  className?: string
}

/** The three visits that run the weights of this visit, with their scores. Empty outside the loop. */
export function SameLayer({ visit, scores, scoreMedian, className }: SameLayerProps) {
  const info = visitInfo(visit)
  if (!info.isCore) return null
  return (
    <ul className={cx('flex flex-wrap items-center gap-x-4 gap-y-1', className)}>
      {coreLayerVisits(info.physicalLayer).map((other) => (
        <li key={other} className="inline-flex items-center gap-1.5 whitespace-nowrap">
          <PassDot passNum={visitInfo(other).passNum} />
          <span className={cx('num', other === visit ? 'font-semibold text-slate-900' : 'text-slate-500')}>V{other}</span>
          <ScoreChip score={scores[other]} scoreMedian={scoreMedian} />
        </li>
      ))}
    </ul>
  )
}
