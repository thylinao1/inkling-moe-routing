import { expertTag } from '../../lib/format'
import { coordLabel, coreLayerVisits, visitInfo } from '../../lib/visits'
import { PaneLabel, Segmented, Stepper, Swap, type Option } from '../../ui'
import type { ExpertRow } from './model'

interface PassSwitchProps {
  visit: number
  anchors: ReadonlySet<number>
  onVisit: (visit: number) => void
}

/** Shows the same expert on another pass of the same physical layer. */
function PassSwitch({ visit, anchors, onVisit }: PassSwitchProps) {
  const options: Option<number>[] = coreLayerVisits(visitInfo(visit).physicalLayer).map((passVisit, index) => ({
    value: passVisit,
    label: `Pass ${index + 1}`,
    disabled: !anchors.has(passVisit),
  }))
  return <Segmented label="Pass" size="sm" options={options} value={visit} onChange={onVisit} />
}

interface SlotSelectorsProps extends PassSwitchProps {
  row: ExpertRow
  rows: readonly ExpertRow[]
  onExpert: (expert: number) => void
}

/** The head of the dashboard: which expert, on which pass. */
export function SlotSelectors({ row, rows, visit, anchors, onVisit, onExpert }: SlotSelectorsProps) {
  const neighbour = (id: number): number | undefined => (rows.some((entry) => entry.id === id) ? id : undefined)
  const previous = neighbour(row.id - 1)
  const next = neighbour(row.id + 1)
  return (
    <div className="pt-1 pb-0.5">
      <PaneLabel className="text-center">Mixture of experts</PaneLabel>
      <div className="mt-2 flex flex-wrap items-center justify-center gap-2">
        <Stepper
          label="Expert"
          value={<Swap id={row.id}>{expertTag(row.id)}</Swap>}
          onPrev={previous === undefined ? undefined : () => onExpert(previous)}
          onNext={next === undefined ? undefined : () => onExpert(next)}
          prevLabel={previous === undefined ? undefined : `Expert ${expertTag(previous)}`}
          nextLabel={next === undefined ? undefined : `Expert ${expertTag(next)}`}
        />
        {visitInfo(visit).isCore ? <PassSwitch visit={visit} anchors={anchors} onVisit={onVisit} /> : null}
      </div>
      <p className="mt-2 text-center">
        <span className="num inline-block rounded border border-slate-200 bg-slate-50 px-2 py-0.5 text-mini font-medium whitespace-nowrap text-sky-700 uppercase">
          {coordLabel(visit)} · {expertTag(row.id)}
        </span>
      </p>
    </div>
  )
}
