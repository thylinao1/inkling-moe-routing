import { X } from 'lucide-react'
import type { ReactNode } from 'react'
import { hrefFor } from '../../../app/router'
import { useBundles } from '../../../data/bundles'
import type { VisitRecord } from '../../../data/types'
import { fmt, fmtInt } from '../../../lib/format'
import { BLOCK_POSITION_LABELS, N_BLOCKS, visitInfo } from '../../../lib/visits'
import { Button, CoordTag, cx, Panel, Swap } from '../../../ui'
import type { MetricSpec } from '../metrics'
import { SameLayer } from '../SameLayer'

const NEEDS = ['atlas'] as const

interface ReadingProps {
  label: ReactNode
  /** Changes with the value, so the new one is swapped in. */
  id: string
  value: string
  positive?: boolean
}

function Reading({ label, id, value, positive = false }: ReadingProps) {
  return (
    <div className="whitespace-nowrap">
      <dt className="text-mini text-slate-500">{label}</dt>
      <dd className={cx('num mt-0.5 text-sm font-semibold', positive ? 'text-emerald-700' : 'text-slate-900')}>
        <Swap id={id}>{value}</Swap>
      </dd>
    </div>
  )
}

/** Atlas link for the visits the atlas holds. Shows nothing until the atlas has loaded. */
function AtlasLink({ visit }: { visit: number }) {
  const bundles = useBundles(NEEDS)
  if (bundles.status !== 'ready' || !bundles.data.atlas.anchor_visits.includes(visit)) return null
  return (
    <a href={hrefFor('atlas', { visit })} className="tx font-medium whitespace-nowrap text-sky-700 underline-offset-2 hover:text-sky-800 hover:underline">
      <span className="num">V{visit}</span> in the expert atlas
    </a>
  )
}

interface PinnedVisitProps {
  visits: readonly VisitRecord[]
  visit: number
  metric: MetricSpec
  /** Mean explanation score per visit. */
  scores: readonly number[]
  scoreMedian: number
  onClear: () => void
}

/**
 * The Clear button leaves with its panel. After a keyboard activation the focus goes to the rail
 * button of the cleared visit, or to the Visit stepper when that button is not there.
 */
function focusAfterClear(origin: Element, visit: number): void {
  const card: ParentNode = origin.closest('[aria-labelledby="hero-title"]') ?? document
  requestAnimationFrame(() => {
    const target =
      card.querySelector<HTMLButtonElement>(`[data-testid="visit-chart"] button[data-visit="${visit}"]`) ??
      card.querySelector<HTMLButtonElement>('[data-testid="visit-stepper"] button')
    target?.focus()
  })
}

/** Readout of the pinned visit: where it sits, the plotted metric, its scores and its siblings. */
export function PinnedVisit({ visits, visit, metric, scores, scoreMedian, onClear }: PinnedVisitProps) {
  const record = visits[visit]
  const info = visitInfo(visit)
  return (
    <div className="fade-in mt-4">
      <Panel
        label="Pinned visit"
        testId="pinned-visit"
        actions={
          <span
            onClick={(event) => {
              // A click made from the keyboard has a detail of 0.
              if (event.detail === 0) focusAfterClear(event.currentTarget, visit)
            }}
          >
            <Button size="sm" tone="quiet" onClick={onClear} ariaLabel={`Clear the pinned visit V${visit}`}>
              <X aria-hidden className="size-3" />
              Clear
            </Button>
          </span>
        }
      >
        <div className="mt-1 flex flex-wrap items-start gap-x-7 gap-y-3 text-xs">
          <div className="min-w-44">
            <Swap id={visit}>
              <CoordTag visit={visit} className="text-sm font-semibold" />
            </Swap>
            <p className="mt-0.5 text-mini text-slate-500">
              Block {info.unrolledBlock} of {N_BLOCKS}, {BLOCK_POSITION_LABELS[info.posInBlock].toLowerCase()}
            </p>
          </div>
          <dl className="flex flex-wrap gap-x-7 gap-y-3">
            {metric.lines.map((line) => (
              <Reading key={line.field} id={`${line.field}-${visit}`} label={line.label} value={fmt(record[line.field], metric.digits)} />
            ))}
            <Reading id={`score-${visit}`} label="Explanation score" value={fmt(record.s3_pos_jev_mean, 3)} positive />
            <Reading id={`negative-${visit}`} label="Negative explanation score" value={fmt(record.s3_neg_jev_mean, 3)} />
            <Reading id={`best-${visit}`} label="Best explanation score" value={fmt(record.s3_best_jev_mean, 3)} />
            <Reading id={`dead-${visit}`} label="Unused experts" value={fmtInt(record.n_dead_experts)} />
          </dl>
        </div>
        <div className="mt-3 flex min-h-7 flex-wrap items-center gap-x-4 gap-y-1.5 border-t border-slate-100 pt-2.5 text-xs">
          {info.isCore ? (
            <>
              <span className="text-mini text-slate-500">Explanation score of the same layer on each pass</span>
              <SameLayer visit={visit} scores={scores} scoreMedian={scoreMedian} />
            </>
          ) : (
            <span className="text-mini text-slate-500">This layer runs once, outside the loop.</span>
          )}
          <span className="ml-auto">
            <AtlasLink visit={visit} />
          </span>
        </div>
      </Panel>
    </div>
  )
}
