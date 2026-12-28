import { useMemo } from 'react'
import type { LoopOverview } from '../../../data/types'
import { INK, POSITIVE } from '../../../lib/colors'
import { BLOCK_POSITION_LABELS, BLOCK_SIZE, visitInfo } from '../../../lib/visits'
import { Card, CardBody, CardHeader, GuideBar, LegendItem, Panel, Swap } from '../../../ui'
import { CorrBadge } from '../CorrBadge'
import { coreMeanAtPosition, METRICS, type MetricId, type MetricSpec, type Scope } from '../metrics'
import { BlockPlot, type BlockLine } from './BlockPlot'

const CAPSULE_NOTE = 'The cells under the plot are tinted by the explanation score over the core visits, white at the median of the six positions.'

function positionValues(read: (position: number) => number | null | undefined): (number | null)[] {
  return Array.from({ length: BLOCK_SIZE }, (_, position) => read(position) ?? null)
}

function blockLines(overview: LoopOverview, metric: MetricSpec): BlockLine[] {
  const profile = overview.jev_score_correlations.by_block_pos
  const metricLines = metric.lines.map((line, index): BlockLine => {
    const { blockField } = line
    return {
      // The same id for every metric, so the plot keeps the line and morphs it to the new values.
      id: `metric-${index}`,
      label: line.compact,
      axis: 'left',
      color: INK[900],
      digits: metric.digits,
      dashed: line.dashed,
      values: positionValues((position) =>
        blockField ? profile[String(position)]?.[blockField] : coreMeanAtPosition(overview.visits_48, line.field, position),
      ),
    }
  })
  return [
    ...metricLines,
    {
      id: 'score-core',
      label: 'Explanation score',
      axis: 'right',
      color: POSITIVE.fill,
      digits: 3,
      values: positionValues((position) => profile[String(position)]?.core36_jev_mean),
    },
    {
      id: 'score-all',
      label: 'Score, all 48 visits',
      axis: 'right',
      color: POSITIVE.fill,
      digits: 3,
      dashed: true,
      thin: true,
      values: positionValues((position) => profile[String(position)]?.all48_jev_mean),
    },
  ]
}

interface BlockCardProps {
  overview: LoopOverview
  metric: MetricId
  scope: Scope
  pinned: number | null
}

export function BlockCard({ overview, metric, scope, pinned }: BlockCardProps) {
  const spec = METRICS[metric]
  const lines = useMemo(() => blockLines(overview, spec), [overview, spec])
  const highlighted = pinned === null ? null : visitInfo(pinned).posInBlock
  return (
    <Card labelledBy="block-title" className="h-full">
      <CardHeader
        id="block-title"
        title="Why explanation scores form a 6-layer sawtooth"
        subtitle="Inkling groups layers into 6-layer attention blocks (5 local sliding-window layers plus 1 full-attention layer). Each point averages the 6 looped core blocks at that position."
        actions={
          <CorrBadge
            rows={[{ key: 'position', correlation: overview.jev_score_correlations.pos_in_block }]}
            scope={scope}
            ariaLabel="Correlation of block position with the explanation score"
          />
        }
      />
      <CardBody>
        <GuideBar tone="finding" label="Takeaway" swapKey={metric} className="mb-3">
          {spec.blockTakeaway}
        </GuideBar>
        <Panel label="Mean by block position" help={CAPSULE_NOTE} bodyClassName="px-1.5!">
          <div className="mb-3 flex flex-wrap items-center justify-center gap-x-4 gap-y-1">
            {lines.map((line) => (
              <LegendItem key={line.id} color={line.color} shape={line.dashed ? 'dash' : 'line'}>
                <Swap id={line.label}>{line.label}</Swap>
              </LegendItem>
            ))}
          </div>
          <BlockPlot
            lines={lines}
            leftDigits={spec.blockTickDigits}
            scoreLineId="score-core"
            highlighted={highlighted}
            positionLabels={BLOCK_POSITION_LABELS}
            ariaLabel={`${spec.lines.map((line) => line.label).join(' and ')} and explanation score by position inside a block of six`}
          />
        </Panel>
      </CardBody>
    </Card>
  )
}
