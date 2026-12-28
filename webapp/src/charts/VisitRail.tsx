import { useCallback, useMemo, useState, type KeyboardEvent } from 'react'
import { INK, PASS, PASS_TEXT } from '../lib/colors'
import { cssVars, revealState, useInView } from '../lib/motion'
import { coordLabel, siblingVisits, visitInfo } from '../lib/visits'
import { cx } from '../ui/cx'
import { RAIL_METRICS, visitLayout, type RailSize, type VisitLayout } from './layout'
import { useMeasure } from './useMeasure'

export interface VisitRailProps {
  /** Width in px. When omitted the rail fills its container and follows its size. */
  width?: number
  /** A layout computed by the parent, when the rail has to line up with a plot above it. */
  layout?: VisitLayout
  size?: RailSize
  /** Cell colour. null leaves the cell white. */
  fill?: (visit: number) => string | null
  /** Cells that are not enabled are dimmed and cannot be selected. Default: all enabled. */
  enabled?: (visit: number) => boolean
  selected?: number | null
  /** Controlled hover. Leave undefined to let the rail track hover itself. */
  hovered?: number | null
  onHover?: (visit: number | null) => void
  onSelect?: (visit: number) => void
  /** Extra visits to ring, for example the three passes of the layer being inspected. */
  highlight?: readonly number[]
  /** Stage names (Prelude, Pass 1, ...) above the cells. */
  showStages?: boolean
  /** Physical layer range under each capsule. Only drawn at size lg. */
  showLayers?: boolean
  /** Ring the other passes of the active visit and join them with arcs. */
  showSiblings?: boolean
  ariaLabel: string
  /** Accessible name of one cell. Defaults to its coordinate. */
  describe?: (visit: number) => string
  className?: string
}

interface SizeSpec {
  cellHeight: (cell: number) => number
  numbers: boolean
  capsuleRadius: number
  cellRadius: number
}

const SIZE: Record<RailSize, SizeSpec> = {
  lg: { cellHeight: (cell) => Math.round(Math.min(26, Math.max(16, cell))), numbers: true, capsuleRadius: 7, cellRadius: 4 },
  md: { cellHeight: () => 14, numbers: false, capsuleRadius: 5, cellRadius: 3 },
  sm: { cellHeight: () => 8, numbers: false, capsuleRadius: 3, cellRadius: 1.5 },
}

const STAGE_ROW = 20
const ARC_ROW = 10
const LAYER_ROW = 14
const CAPSULE_FILL = 'rgba(226, 232, 240, 0.7)'

function ringFor(state: 'selected' | 'active' | 'linked' | 'none'): string | undefined {
  if (state === 'selected') return `0 0 0 2px ${INK[900]}`
  if (state === 'active') return `0 0 0 1.5px ${INK[500]}`
  if (state === 'linked') return '0 0 0 1.5px #0ea5e9'
  return undefined
}

/**
 * The 48 visits as a row of cells, grouped into capsules of six like the loop diagram on
 * Neuronpedia. It is the shared x-axis of the app: the same rail picks a visit, shows where a
 * layer sits in the unrolled model, and carries a colour encoding (for example explanation score).
 */
export function VisitRail({
  width: widthProp,
  layout: layoutProp,
  size = 'lg',
  fill,
  enabled,
  selected = null,
  hovered: hoveredProp,
  onHover,
  onSelect,
  highlight,
  showStages = false,
  showLayers = false,
  showSiblings = false,
  ariaLabel,
  describe,
  className,
}: VisitRailProps) {
  const [measureRef, measured] = useMeasure<HTMLDivElement>()
  const [viewRef, seen] = useInView<HTMLDivElement>()
  const standalone = !layoutProp && widthProp === undefined
  // A rail inside a chart arrives with the chart. Only a rail that stands alone watches for itself:
  // otherwise a chart whose lower edge is below the fold would be drawn over an empty rail.
  const rootRef = useCallback(
    (node: HTMLDivElement | null) => {
      if (!standalone) return
      measureRef(node)
      viewRef(node)
    },
    [standalone, measureRef, viewRef],
  )
  const [ownHover, setOwnHover] = useState<number | null>(null)
  const hovered = hoveredProp === undefined ? ownHover : hoveredProp
  const width = layoutProp?.width ?? widthProp ?? measured
  const layout = useMemo(
    () => layoutProp ?? (width > 0 ? visitLayout(width, RAIL_METRICS[size]) : null),
    [layoutProp, width, size],
  )
  const spec = SIZE[size]
  const metrics = RAIL_METRICS[size]

  const setHover = (visit: number | null): void => {
    if (hoveredProp === undefined) setOwnHover(visit)
    onHover?.(visit)
  }

  const isEnabled = (visit: number): boolean => (enabled ? enabled(visit) : true)
  const active = hovered ?? selected
  const linked = new Set<number>(highlight ?? [])
  if (showSiblings && active !== null) for (const visit of siblingVisits(active)) linked.add(visit)

  const cellHeight = layout ? spec.cellHeight(layout.cell) : 0
  const capsuleHeight = cellHeight + 2 * metrics.capsulePad
  const stageRow = showStages ? STAGE_ROW : 0
  const arcRow = showSiblings ? ARC_ROW : 0
  const layerRow = showLayers && size === 'lg' ? LAYER_ROW : 0
  const height = stageRow + capsuleHeight + arcRow + layerRow
  const interactive = onSelect !== undefined
  const firstEnabled = layout?.cells.find((cell) => isEnabled(cell.visit))?.visit ?? 0
  const tabStop = selected !== null && isEnabled(selected) ? selected : firstEnabled
  const showNumbers = spec.numbers && layout !== null && layout.cell >= 15
  const numberSize = layout !== null && layout.cell >= 20 ? 10 : 9

  const onKeyDown = (event: KeyboardEvent<HTMLDivElement>): void => {
    if (!['ArrowLeft', 'ArrowRight', 'Home', 'End'].includes(event.key)) return
    const buttons = Array.from(event.currentTarget.querySelectorAll<HTMLButtonElement>('button[data-visit]'))
    if (buttons.length === 0) return
    const index = buttons.indexOf(document.activeElement as HTMLButtonElement)
    let next = index
    if (event.key === 'Home') next = 0
    else if (event.key === 'End') next = buttons.length - 1
    else if (event.key === 'ArrowRight') next = Math.min(buttons.length - 1, index + 1)
    else next = Math.max(0, index - 1)
    event.preventDefault()
    buttons[next]?.focus()
  }

  const arcs = useMemo(() => {
    if (!layout || !showSiblings || active === null) return []
    const info = visitInfo(active)
    if (!info.isCore) return []
    const centres = [active, ...siblingVisits(active)].sort((a, b) => a - b).map((visit) => layout.cells[visit].cx)
    return centres.slice(1).map((to, index) => {
      const from = centres[index]
      return `M ${from} 0 C ${from} ${ARC_ROW + 2} ${to} ${ARC_ROW + 2} ${to} 0`
    })
  }, [layout, showSiblings, active])

  return (
    <div ref={rootRef} data-reveal={standalone ? revealState(seen && layout !== null) : undefined} className={cx('w-full', className)}>
      {layout ? (
        <div
          role="group"
          aria-label={ariaLabel}
          onKeyDown={interactive ? onKeyDown : undefined}
          onMouseLeave={() => setHover(null)}
          className="relative select-none"
          style={{ width: layout.width, height }}
        >
          {showStages
            ? layout.stages.map((stage) => (
                <div
                  key={stage.stage}
                  aria-hidden
                  className="absolute top-0 flex flex-col items-center"
                  style={{ left: stage.x, width: stage.width, height: STAGE_ROW }}
                >
                  <span
                    className="text-micro font-medium whitespace-nowrap"
                    style={{ color: PASS_TEXT[stage.passNum], fontFamily: 'var(--font-sans)' }}
                  >
                    {stage.width >= 44 ? stage.label : ''}
                  </span>
                  <span
                    className="absolute bottom-[3px] h-0.5 w-full rounded-full"
                    style={{ background: stage.passNum === 0 ? INK[300] : PASS[stage.passNum] }}
                  />
                </div>
              ))
            : null}

          {layout.blocks.map((block) => (
            <div
              key={block.index}
              aria-hidden
              className="absolute"
              style={{
                left: block.x,
                top: stageRow,
                width: block.width,
                height: capsuleHeight,
                borderRadius: spec.capsuleRadius,
                background: CAPSULE_FILL,
              }}
            />
          ))}

          {layout.cells.map((cell) => {
            const visit = cell.visit
            const on = isEnabled(visit)
            const state = !on
              ? 'none'
              : visit === selected
                ? 'selected'
                : visit === hovered
                  ? 'active'
                  : linked.has(visit)
                    ? 'linked'
                    : 'none'
            const background = on ? (fill?.(visit) ?? '#ffffff') : 'transparent'
            const style = {
              ...cssVars({ '--i': visit }),
              left: cell.x,
              top: stageRow + metrics.capsulePad,
              width: layout.cell,
              height: cellHeight,
              borderRadius: spec.cellRadius,
              background,
              boxShadow: ringFor(state),
              fontSize: numberSize,
              zIndex: state === 'none' ? undefined : 1,
            }
            const classes = cx(
              'cell-in num absolute flex items-center justify-center p-0 leading-none transition-[box-shadow,transform,background-color] duration-150 ease-out',
              interactive && on && 'active:scale-90',
              state === 'active' && 'scale-110',
              on ? (state === 'selected' ? 'font-semibold text-slate-900' : 'font-medium text-slate-700') : 'text-slate-400',
              !on && 'opacity-70',
            )
            const label = describe ? describe(visit) : coordLabel(visit)
            if (interactive && on) {
              return (
                <button
                  key={visit}
                  type="button"
                  data-visit={visit}
                  aria-label={label}
                  aria-pressed={visit === selected}
                  tabIndex={visit === tabStop ? 0 : -1}
                  onClick={() => onSelect(visit)}
                  onMouseEnter={() => setHover(visit)}
                  onFocus={() => setHover(visit)}
                  onBlur={() => setHover(null)}
                  className={classes}
                  style={style}
                >
                  {showNumbers ? visit : null}
                </button>
              )
            }
            return (
              <div
                key={visit}
                aria-hidden={!on || undefined}
                title={on ? label : undefined}
                onMouseEnter={on ? () => setHover(visit) : undefined}
                className={classes}
                style={style}
              >
                {showNumbers ? visit : null}
              </div>
            )
          })}

          {arcRow > 0 ? (
            <svg
              aria-hidden
              width={layout.width}
              height={ARC_ROW + 2}
              className="pointer-events-none absolute left-0 overflow-visible"
              style={{ top: stageRow + capsuleHeight - metrics.capsulePad + 1 }}
            >
              {arcs.map((d) => (
                <path key={d} className="fade-in" d={d} fill="none" stroke="#0ea5e9" strokeWidth={1.25} strokeLinecap="round" />
              ))}
            </svg>
          ) : null}

          {layerRow > 0
            ? layout.blocks.map((block) => {
                const first = visitInfo(block.index * 6).physicalLayer
                return (
                  <div
                    key={block.index}
                    aria-hidden
                    className="num absolute text-center text-[9px] leading-none whitespace-nowrap text-slate-500"
                    style={{ left: block.x, width: block.width, top: stageRow + capsuleHeight + arcRow + 4 }}
                  >
                    {block.width >= 64 ? `L${first} to L${first + 5}` : `L${first}`}
                  </div>
                )
              })
            : null}
        </div>
      ) : (
        <div style={{ height: 40 }} />
      )}
    </div>
  )
}
