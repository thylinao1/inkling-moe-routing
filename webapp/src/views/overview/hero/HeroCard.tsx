import { useMemo } from 'react'
import { ScoreLegend, VisitChart, type VisitSeries } from '../../../charts'
import type { LoopOverview, VisitRecord } from '../../../data/types'
import { INK, POSITIVE, scoreColor } from '../../../lib/colors'
import { fmt, visitTag } from '../../../lib/format'
import { coordLabel } from '../../../lib/visits'
import { Card, CardBody, CardHeader, GuideBar, Pills, Segmented, Stepper, Swap } from '../../../ui'
import { CorrBadge } from '../CorrBadge'
import { isInScope, METRIC_IDS, METRICS, stepVisit, type MetricId, type MetricSpec, type Scope } from '../metrics'
import { PinnedVisit } from './PinnedVisit'
import { VisitDetails } from './VisitDetails'

const METRIC_OPTIONS = METRIC_IDS.map((id) => ({ value: id, label: METRICS[id].pill }))
const SCOPE_OPTIONS: { value: Scope; label: string }[] = [
  { value: 'all48', label: 'All 48' },
  { value: 'core36', label: 'Core 36' },
]
const SCORE_AXIS = { color: POSITIVE.text, format: (value: number) => fmt(value, 2) }
const CHART_HEIGHT = 280

function heroSeries(metric: MetricSpec, visits: readonly VisitRecord[]): VisitSeries[] {
  const lines = metric.lines.map((line, index): VisitSeries => {
    const { ciField } = line
    return {
      // The same id for every metric, so the chart keeps the line and morphs it to the new values.
      id: `metric-${index}`,
      label: line.label,
      axis: 'left',
      color: INK[900],
      values: visits.map((visit) => visit[line.field]),
      ci: ciField ? visits.map((visit) => visit[ciField]) : undefined,
      dashed: line.dashed,
    }
  })
  const score: VisitSeries = {
    id: 'score',
    label: 'Explanation score',
    axis: 'right',
    color: POSITIVE.fill,
    values: visits.map((visit) => visit.s3_pos_jev_mean),
  }
  return [...lines, score]
}

interface HeroCardProps {
  overview: LoopOverview
  metric: MetricId
  onMetric: (metric: MetricId) => void
  scope: Scope
  onScope: (scope: Scope) => void
  /** Mean explanation score per visit, and its median. */
  scores: readonly number[]
  scoreMedian: number
  pinned: number | null
  onPin: (visit: number | null) => void
  hovered: number | null
  onHover: (visit: number | null) => void
  /** Pins a visit in scope, or clears it when it is the pinned one. */
  onToggle: (visit: number) => void
}

interface VisitStepperProps {
  pinned: number | null
  scope: Scope
  onPin: (visit: number | null) => void
}

/** Steps the pinned visit through the visits in scope. */
function VisitStepper({ pinned, scope, onPin }: VisitStepperProps) {
  const previous = stepVisit(pinned, -1, scope)
  const next = stepVisit(pinned, 1, scope)
  return (
    <Stepper
      label="Visit"
      testId="visit-stepper"
      className="shrink-0"
      value={
        <span className="inline-block min-w-[17ch] text-center">
          <Swap id={pinned ?? 'none'}>{pinned === null ? 'none pinned' : coordLabel(pinned)}</Swap>
        </span>
      }
      onPrev={previous === null ? undefined : () => onPin(previous)}
      onNext={next === null ? undefined : () => onPin(next)}
      prevLabel={previous === null ? undefined : `Pin visit ${visitTag(previous)}`}
      nextLabel={next === null ? undefined : `Pin visit ${visitTag(next)}`}
    />
  )
}

export function HeroCard({ overview, metric, onMetric, scope, onScope, scores, scoreMedian, pinned, onPin, hovered, onHover, onToggle }: HeroCardProps) {
  const spec = METRICS[metric]
  const visits = overview.visits_48
  const series = useMemo(() => heroSeries(spec, visits), [spec, visits])
  const leftAxis = useMemo(() => ({ format: (value: number) => fmt(value, spec.tickDigits) }), [spec])
  const hasInterval = spec.lines.some((line) => line.ciField)
  const names = spec.lines.map((line) => line.label).join(' and ')
  const corrRows = spec.lines.map((line) => ({
    key: line.field,
    label: spec.lines.length > 1 ? line.short : undefined,
    correlation: overview.jev_score_correlations[line.field],
  }))
  return (
    <Card labelledBy="hero-title">
      <CardHeader
        id="hero-title"
        title="Routing behavior vs. Neuronpedia explanation score across 48 visits"
        subtitle="Compare the chosen routing metric (black line, left axis) against Neuronpedia's 7.08M-neuron explanation score (green line, right axis) across every visit."
        actions={
          <>
            <Segmented label="Visits in the correlation" options={SCOPE_OPTIONS} value={scope} onChange={onScope} />
            <CorrBadge rows={corrRows} scope={scope} ariaLabel={`Correlation of ${names} with the explanation score`} testId="corr-badge" />
          </>
        }
      />
      <CardBody>
        <div className="mb-3 flex flex-wrap items-center justify-between gap-x-4 gap-y-3">
          <div data-testid="metric-pills" className="min-w-0">
            <Pills label="Routing metric" options={METRIC_OPTIONS} value={metric} onChange={onMetric} />
          </div>
          <VisitStepper pinned={pinned} scope={scope} onPin={onPin} />
        </div>
        <GuideBar tone="finding" label="What this shows" swapKey={metric} className="mb-4">
          <strong className="font-medium text-slate-900">{spec.takeaway}</strong>{' '}
          <span className="text-slate-600">{spec.meaning}</span>
        </GuideBar>
        <VisitChart
          ariaLabel={`${names} and explanation score across the 48 visits`}
          series={series}
          height={CHART_HEIGHT}
          left={leftAxis}
          right={SCORE_AXIS}
          railFill={(visit) => scoreColor(scores[visit], scoreMedian)}
          railEnabled={scope === 'core36' ? (visit) => isInScope(visit, scope) : undefined}
          selected={pinned}
          onSelect={onToggle}
          hovered={hovered}
          onHover={onHover}
          tooltip={(visit) => <VisitDetails record={visits[visit]} plotted={metric} />}
        />
        <div className="mt-3 flex flex-wrap items-center justify-between gap-x-6 gap-y-1 px-[46px]">
          <ScoreLegend median={scoreMedian} />
          {hasInterval ? (
            <p className="text-micro text-slate-500">Line: mean over tokens. Band: 95% interval of the mean over prompts, so the line can lie outside the band.</p>
          ) : null}
        </div>
        {pinned !== null ? <PinnedVisit visits={visits} visit={pinned} metric={spec} scores={scores} scoreMedian={scoreMedian} onClear={() => onPin(null)} /> : null}
      </CardBody>
    </Card>
  )
}
