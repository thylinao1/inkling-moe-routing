import { Repeat } from 'lucide-react'
import { useCallback, useId, useMemo, type KeyboardEvent } from 'react'
import { useMeasure } from '../../../charts'
import { PASS_TEXT } from '../../../lib/colors'
import { layerTag } from '../../../lib/format'
import { cssVars, lastInputWasKeyboard, revealState, useInView } from '../../../lib/motion'
import { ALL_VISITS, CORE_START_LAYER, N_PASSES, siblingVisits, STAGES, visitInfo } from '../../../lib/visits'
import { cx } from '../../../ui'
import { DIAGRAM_HEIGHT, loopLayout, ROUTE_KEYS, ROWS_BOTTOM, ROWS_TOP, visitForKey, type LoopLayout } from './loopLayout'
import { RouteArrows } from './RouteArrows'
import { RouteCapsule, type CellState } from './RouteCapsule'

/** sky-50 at half strength on white. Opaque, so a label on a line can cover the line. */
const REGION_FILL = '#f8fcff'
const STAGE_LABEL = 'text-mini font-semibold tracking-[0.04em] whitespace-nowrap text-slate-400 uppercase'
/** How far the column mark reaches past its cells. */
const COLUMN_BLEED = 4
const COLUMN_TOP = ROWS_TOP - 20

const ROUTE_TEXT = [
  ...STAGES.map((span) => `${span.label}: visits ${span.start} to ${span.end} run layers ${layerTag(span.layerStart)} to ${layerTag(span.layerEnd)}.`),
  `After each pass but the last, the route returns to ${layerTag(CORE_START_LAYER)}. After pass ${N_PASSES} it goes on to the coda.`,
].join(' ')

/** Region, stage names, pass names and layer tags: everything that does not respond to a press. */
function Labels({ layout, activeLayer }: { layout: LoopLayout; activeLayer: number | null }) {
  return (
    <div aria-hidden>
      {layout.sides.map(({ span, x, width }) => (
        <div key={span.stage}>
          <div className={cx('absolute text-center', STAGE_LABEL)} style={{ left: x, width, top: ROWS_TOP - 22 }}>
            {span.label}
          </div>
          <div className="num absolute text-center text-[9px] leading-none whitespace-nowrap text-slate-500" style={{ left: x, width, top: ROWS_BOTTOM + 8 }}>
            {layerTag(span.layerStart)} to {layerTag(span.layerEnd)}
          </div>
        </div>
      ))}
      <div className="absolute top-2 flex items-center justify-center gap-2" style={{ left: layout.region.x, width: layout.region.width }}>
        <Repeat className="size-3.5 text-sky-700" strokeWidth={1.75} />
        <span className={STAGE_LABEL}>Looped core</span>
        <span className="text-mini font-medium text-sky-700">{N_PASSES} passes, shared weights</span>
      </div>
      {layout.columns.map((column) => (
        <div
          key={column.layer}
          className={cx('num absolute text-center text-micro leading-none', column.layer === activeLayer ? 'font-semibold text-slate-900' : 'text-slate-500')}
          style={{ left: column.x, width: column.width, top: ROWS_TOP - 14 }}
        >
          {layerTag(column.layer)}
        </div>
      ))}
      {layout.rows.map(({ span, x, centre }) => (
        <div key={span.stage} className="absolute text-mini leading-none font-medium whitespace-nowrap" style={{ left: x, top: centre - 17, color: PASS_TEXT[span.passNum] }}>
          {span.label}
        </div>
      ))}
      {layout.returns.map((label) => (
        <div
          key={label.id}
          className="rise-in absolute -translate-x-1/2 px-2 text-micro whitespace-nowrap text-slate-500"
          style={{ ...cssVars({ '--rise-delay': `${label.delay}ms` }), left: label.x, top: label.y - 7, background: REGION_FILL }}
        >
          Back to {layerTag(CORE_START_LAYER)}
        </div>
      ))}
    </div>
  )
}

export interface LoopPathProps {
  /** Mean explanation score per visit. */
  scores: readonly number[]
  scoreMedian: number
  isEnabled: (visit: number) => boolean
  pinned: number | null
  hovered: number | null
  onHover: (visit: number | null) => void
  onToggle: (visit: number) => void
}

/**
 * The route of one token through the 48 visits, after the looped-layer diagram on Neuronpedia. The
 * three visits of a core layer share a column. The first time it is seen, the route is laid in the
 * order the token takes it: prelude, pass 1, back, pass 2, back, pass 3, coda.
 */
export function LoopPath({ scores, scoreMedian, isEnabled, pinned, hovered, onHover, onToggle }: LoopPathProps) {
  const textId = useId()
  const [measureRef, width] = useMeasure<HTMLDivElement>()
  const [viewRef, seen] = useInView<HTMLDivElement>()
  const ref = useCallback(
    (node: HTMLDivElement | null) => {
      measureRef(node)
      viewRef(node)
    },
    [measureRef, viewRef],
  )
  const layout = useMemo(() => (width > 0 ? loopLayout(width) : null), [width])

  const enabled = ALL_VISITS.filter(isEnabled)
  const active = hovered ?? pinned
  const siblings = active === null ? [] : siblingVisits(active)
  const activeInfo = active === null ? null : visitInfo(active)
  const activeLayer = activeInfo?.isCore ? activeInfo.physicalLayer : null
  const activeColumn = layout?.columns.find((column) => column.layer === activeLayer)
  const tabStop = pinned !== null && isEnabled(pinned) ? pinned : (enabled[0] ?? 0)

  const stateOf = (visit: number): CellState => {
    if (visit === pinned) return 'pinned'
    if (visit === hovered) return 'hovered'
    return siblings.includes(visit) ? 'linked' : 'none'
  }

  const onKeyDown = (event: KeyboardEvent<HTMLDivElement>): void => {
    if (!ROUTE_KEYS.includes(event.key)) return
    const from = Number((event.target as HTMLElement).dataset.visit)
    if (Number.isNaN(from)) return
    event.preventDefault()
    const target = visitForKey(from, event.key, enabled)
    if (target !== null) event.currentTarget.querySelector<HTMLButtonElement>(`button[data-visit="${target}"]`)?.focus()
  }

  return (
    <div ref={ref} data-reveal={revealState(seen && layout !== null)} className="scroll-quiet w-full overflow-x-auto overflow-y-hidden">
      <p id={textId} className="sr-only">
        {ROUTE_TEXT}
      </p>
      {layout ? (
        <div
          role="group"
          aria-label="Route of one token through the visits"
          aria-describedby={textId}
          onKeyDown={onKeyDown}
          className="relative select-none"
          style={{ width: layout.width, height: DIAGRAM_HEIGHT }}
        >
          <div aria-hidden className="absolute top-0 rounded-xl" style={{ left: layout.region.x, width: layout.region.width, height: layout.region.height, background: REGION_FILL }} />
          {activeColumn ? (
            <div
              aria-hidden
              className="glide fade-in absolute left-0 rounded-md bg-sky-500/10"
              data-instant={lastInputWasKeyboard()}
              style={{
                top: COLUMN_TOP,
                width: activeColumn.width + 2 * COLUMN_BLEED,
                height: ROWS_BOTTOM + COLUMN_BLEED - COLUMN_TOP,
                transform: `translateX(${activeColumn.x - COLUMN_BLEED}px)`,
              }}
            />
          ) : null}
          <RouteArrows arrows={layout.arrows} width={layout.width} />
          <Labels layout={layout} activeLayer={activeLayer} />
          {layout.capsules.map((capsule) => (
            <RouteCapsule
              key={capsule.block}
              capsule={capsule}
              scores={scores}
              scoreMedian={scoreMedian}
              tabStop={tabStop}
              isEnabled={isEnabled}
              stateOf={stateOf}
              onHover={onHover}
              onToggle={onToggle}
            />
          ))}
        </div>
      ) : (
        <div style={{ height: DIAGRAM_HEIGHT }} />
      )}
    </div>
  )
}
