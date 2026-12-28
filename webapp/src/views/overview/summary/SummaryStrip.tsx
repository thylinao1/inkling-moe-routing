import type { LoopOverview } from '../../../data/types'
import { cssVars } from '../../../lib/motion'
import { Card, cx } from '../../../ui'
import { HubsCell } from './HubsCell'
import { LoopDivergenceCell } from './LoopDivergenceCell'
import { RefusalCell } from './RefusalCell'
import { ScoreCorrelateCell } from './ScoreCorrelateCell'

/** Hairlines for a 2-column grid that becomes a 4-column grid at lg. */
const CELL_BORDERS = ['', 'border-l', 'border-t lg:border-t-0 lg:border-l', 'border-t border-l lg:border-t-0']

export function SummaryStrip({ overview }: { overview: LoopOverview }) {
  const cells = [
    { key: 'divergence', node: <LoopDivergenceCell convergence={overview.global_convergence} /> },
    {
      key: 'score',
      node: <ScoreCorrelateCell visits={overview.visits_48} correlation={overview.jev_score_correlations.entropy_sigmoid_mean} />,
    },
    { key: 'hubs', node: <HubsCell visits={overview.visits_48} architecture={overview.architecture} specialization={overview.pass_specialization} /> },
    { key: 'refusal', node: <RefusalCell /> },
  ]
  return (
    <div data-testid="summary-strip">
      <Card as="div" className="grid grid-cols-2 lg:grid-cols-4">
        {cells.map((cell, index) => (
          <div key={cell.key} className={cx('min-w-0 px-5 pt-3.5 pb-4', CELL_BORDERS[index])}>
            <div className="rise-in" style={cssVars({ '--i': index })}>
              {cell.node}
            </div>
          </div>
        ))}
      </Card>
    </div>
  )
}
