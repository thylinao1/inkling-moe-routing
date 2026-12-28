import { extent } from 'd3-array'
import { scaleLinear, type ScaleLinear } from 'd3-scale'
import { area, line } from 'd3-shape'
import { useCallback, useMemo, useState, type MouseEvent, type ReactNode } from 'react'
import { INK, PASS, PASS_TEXT } from '../lib/colors'
import { fmt } from '../lib/format'
import { cssVars, lastInputWasKeyboard, revealState, useInView } from '../lib/motion'
import { BLOCK_POSITION_LABELS, siblingVisits, stageOf, visitInfo } from '../lib/visits'
import { CoordTag } from '../ui/tags'
import { nearestVisit, RAIL_METRICS, visitLayout } from './layout'
import { useMeasure } from './useMeasure'
import { VisitRail } from './VisitRail'

export type AxisSide = 'left' | 'right'

export interface VisitSeries {
  id: string
  label: string
  axis: AxisSide
  /** One value per visit (48). null leaves a gap. */
  values: readonly (number | null)[]
  color: string
  /** line (default), bars from zero, or unconnected dots. */
  kind?: 'line' | 'bars' | 'dots'
  /** Optional interval per visit, drawn as a band around a line. */
  ci?: readonly (readonly [number, number] | null)[]
  dashed?: boolean
  strokeWidth?: number
  /** Hide the per-visit dots of a line. */
  noDots?: boolean
}

export interface AxisSpec {
  /** Fixed domain. Without it the domain follows the data, padded and rounded. */
  domain?: readonly [number, number]
  format?: (value: number) => string
  ticks?: number
  /** Tick label colour. Defaults to slate. */
  color?: string
  /** Start the domain at zero (for bars and counts). */
  zero?: boolean
}

export interface ReferenceLine {
  axis: AxisSide
  value: number
  label: string
  color?: string
  /** End of the line that carries the label. Use the end where the series is further away. */
  labelAt?: 'start' | 'end'
}

export interface VisitChartProps {
  series: readonly VisitSeries[]
  /** Height of the plot area in px, without legend and rail. */
  height?: number
  left?: AxisSpec
  right?: AxisSpec
  referenceLines?: readonly ReferenceLine[]
  /** Rail cell colour. */
  railFill?: (visit: number) => string | null
  railEnabled?: (visit: number) => boolean
  selected?: number | null
  onSelect?: (visit: number) => void
  /** Called with the hovered visit, or null when the pointer leaves. */
  onHover?: (visit: number | null) => void
  /** Rows shown in the hover card under the coordinate header. */
  tooltip?: (visit: number) => ReactNode
  ariaLabel: string
  /** Hide the built-in legend row, when the parent draws its own. */
  hideLegend?: boolean
  /** Leave out the rail, for a plot stacked above another VisitChart that shows it. */
  hideRail?: boolean
  /**
   * Controlled hover, to keep stacked charts in step: pass the same value and the same
   * onHover to each chart. Leave undefined to let the chart track hover itself.
   */
  hovered?: number | null
}

const MARGIN = { top: 30, bottom: 8, axis: 46, noAxis: 10 }
const TOOLTIP_WIDTH = 232
const BAND = INK[100]

function paddedDomain(values: number[], spec: AxisSpec | undefined): [number, number] {
  if (spec?.domain) return [spec.domain[0], spec.domain[1]]
  const [lo, hi] = extent(values)
  if (lo === undefined || hi === undefined) return [0, 1]
  const span = hi - lo || Math.abs(hi) || 1
  const from = spec?.zero ? Math.min(0, lo) : lo - span * 0.08
  return [from, hi + span * 0.08]
}

function seriesValues(series: readonly VisitSeries[], axis: AxisSide): number[] {
  const out: number[] = []
  for (const entry of series) {
    if (entry.axis !== axis) continue
    for (const value of entry.values) if (value !== null && Number.isFinite(value)) out.push(value)
    for (const interval of entry.ci ?? []) if (interval) out.push(interval[0], interval[1])
  }
  return out
}

function makeScale(series: readonly VisitSeries[], axis: AxisSide, spec: AxisSpec | undefined, height: number): ScaleLinear<number, number> | null {
  const values = seriesValues(series, axis)
  if (values.length === 0) return null
  const scale = scaleLinear().domain(paddedDomain(values, spec)).range([height, 0])
  return spec?.domain ? scale : scale.nice(spec?.ticks ?? 5)
}

/** Coordinate header shared by every 48-visit hover card. */
export function VisitTooltipHeader({ visit }: { visit: number }) {
  const info = visitInfo(visit)
  const stage = stageOf(visit)
  return (
    <div className="mb-1.5 border-b border-slate-100 pb-1.5">
      <div className="flex items-center justify-between gap-3">
        <CoordTag visit={visit} className="text-xs font-semibold" />
        <span className="text-micro font-medium" style={{ color: PASS_TEXT[stage.passNum] }}>
          {stage.label}
        </span>
      </div>
      <div className="mt-0.5 text-micro text-slate-500">
        Block {info.unrolledBlock} of 8, {BLOCK_POSITION_LABELS[info.posInBlock].toLowerCase()}
        {info.isCore ? `, weights shared with V${siblingVisits(visit).join(' and V')}` : ''}
      </div>
    </div>
  )
}

/** The card beside the hover column. It follows the column with a transform, never with left or top. */
function HoverCard({ x, y, instant, children }: { x: number; y: number; instant: boolean; children: ReactNode }) {
  return (
    <div
      role="status"
      data-instant={instant}
      className={`pointer-events-none absolute top-0 left-0 z-20 rounded-md border border-slate-200 bg-white px-2.5 py-2 text-mini leading-snug shadow-lift ${instant ? '' : 'hover-card'}`}
      style={{ width: TOOLTIP_WIDTH, transform: `translate(${Math.round(x)}px, ${Math.round(y)}px)` }}
    >
      {children}
    </div>
  )
}

/** One row of a hover card: label left, mono value right. */
export function TooltipRow({ label, value, color }: { label: ReactNode; value: ReactNode; color?: string }) {
  return (
    <div className="flex items-baseline justify-between gap-4 py-px">
      <span className="flex items-center gap-1.5 text-slate-500">
        {color ? <span aria-hidden className="size-1.5 rounded-full" style={{ background: color }} /> : null}
        {label}
      </span>
      <span className="num text-slate-800">{value}</span>
    </div>
  )
}

/**
 * A plot over the 48 visits with the visit rail as its x-axis. Blocks of six are shaded in
 * alternation and dashed lines mark where the prelude, the three passes and the coda meet.
 * Up to two y-axes. Hovering a column (or focusing a rail cell) shows the hover card.
 *
 * The first time the plot is seen, the lines are drawn from visit 0 to visit 47 and the bars grow
 * from zero. After that, a change of metric morphs the lines, and the hover column and its card
 * follow the pointer.
 */
export function VisitChart({
  series,
  height = 260,
  left,
  right,
  referenceLines = [],
  railFill,
  railEnabled,
  selected = null,
  onSelect,
  onHover,
  tooltip,
  ariaLabel,
  hideLegend = false,
  hideRail = false,
  hovered: hoveredProp,
}: VisitChartProps) {
  const [measureRef, width] = useMeasure<HTMLDivElement>()
  const [viewRef, seen] = useInView<HTMLDivElement>()
  const ref = useCallback(
    (node: HTMLDivElement | null) => {
      measureRef(node)
      viewRef(node)
    },
    [measureRef, viewRef],
  )
  const [ownHover, setOwnHover] = useState<number | null>(null)
  const hovered = hoveredProp === undefined ? ownHover : hoveredProp

  const hasRight = series.some((entry) => entry.axis === 'right')
  const marginLeft = MARGIN.axis
  const marginRight = hasRight ? MARGIN.axis : MARGIN.noAxis
  const plotWidth = Math.max(0, width - marginLeft - marginRight)
  const layout = useMemo(() => (plotWidth > 0 ? visitLayout(plotWidth, RAIL_METRICS.lg) : null), [plotWidth])
  const yLeft = useMemo(() => makeScale(series, 'left', left, height), [series, left, height])
  const yRight = useMemo(() => makeScale(series, 'right', right, height), [series, right, height])

  const setHover = (visit: number | null): void => {
    if (hoveredProp === undefined) setOwnHover(visit)
    onHover?.(visit)
  }

  const onMove = (event: MouseEvent<SVGRectElement>): void => {
    if (!layout) return
    const box = event.currentTarget.getBoundingClientRect()
    const visit = nearestVisit(layout, event.clientX - box.left)
    if (visit !== hovered) setHover(visit)
  }

  const scaleFor = (axis: AxisSide): ScaleLinear<number, number> | null => (axis === 'left' ? yLeft : yRight)
  const leftFormat = left?.format ?? ((value: number) => fmt(value, 2))
  const rightFormat = right?.format ?? ((value: number) => fmt(value, 2))
  const active = hovered ?? selected
  const siblings = active !== null ? siblingVisits(active) : []
  // A column reached with the arrow keys is shown at once. Only the pointer is followed.
  const instant = lastInputWasKeyboard()
  const columnAt = (visit: number) => ({ transform: `translateX(${layout?.cells[visit].x ?? 0}px)` })

  const legend = (axis: AxisSide): ReactNode =>
    series
      .filter((entry) => entry.axis === axis)
      .map((entry) => (
        <span key={entry.id} className="inline-flex items-center gap-1.5 text-mini text-slate-600">
          {entry.kind === 'bars' ? (
            <span aria-hidden className="size-2.5 rounded-[2px]" style={{ background: entry.color, opacity: 0.55 }} />
          ) : (
            <span
              aria-hidden
              className="w-3.5 border-t-2"
              style={{ borderColor: entry.color, borderStyle: entry.dashed ? 'dashed' : 'solid' }}
            />
          )}
          {entry.label}
        </span>
      ))

  return (
    <div ref={ref} className="relative w-full" data-testid="visit-chart" data-reveal={revealState(seen && layout !== null)}>
      {hideLegend ? null : (
        <div className="mb-1 flex flex-wrap items-center justify-between gap-x-6 gap-y-1" style={{ paddingLeft: marginLeft, paddingRight: marginRight }}>
          <div className="flex flex-wrap items-center gap-x-4 gap-y-1">{legend('left')}</div>
          <div className="flex flex-wrap items-center gap-x-4 gap-y-1">{legend('right')}</div>
        </div>
      )}

      {layout ? (
        <>
          <svg width={width} height={MARGIN.top + height + MARGIN.bottom} role="img" aria-label={ariaLabel} className="block overflow-visible">
            <g transform={`translate(${marginLeft}, ${MARGIN.top})`}>
              {/* Stage names and their coloured rules */}
              {layout.stages.map((stage) => (
                <g key={stage.stage}>
                  <text
                    x={stage.x + stage.width / 2}
                    y={-16}
                    textAnchor="middle"
                    fontSize={10}
                    fontWeight={500}
                    fill={PASS_TEXT[stage.passNum]}
                    style={{ fontFamily: 'var(--font-sans)' }}
                  >
                    {stage.label}
                  </text>
                  <rect x={stage.x} y={-10} width={stage.width} height={2} rx={1} fill={stage.passNum === 0 ? INK[300] : PASS[stage.passNum]} />
                </g>
              ))}

              {/* Alternating bands for the blocks of six */}
              {layout.blocks.map((block) =>
                block.index % 2 === 0 ? <rect key={block.index} x={block.x} y={0} width={block.width} height={height} rx={4} fill={BAND} /> : null,
              )}

              {/* Horizontal grid on the left axis, or the right axis when it is the only one */}
              {(yLeft ?? yRight)?.ticks(left?.ticks ?? 5).map((tick) => {
                const y = (yLeft ?? yRight)?.(tick) ?? 0
                return <line key={tick} x1={0} x2={plotWidth} y1={y} y2={y} stroke={INK[200]} strokeWidth={1} shapeRendering="crispEdges" />
              })}

              {/* Stage boundaries */}
              {layout.boundaries.map((boundary) => (
                <line
                  key={boundary.visit}
                  x1={boundary.x}
                  x2={boundary.x}
                  y1={-6}
                  y2={height}
                  stroke={INK[400]}
                  strokeWidth={1}
                  strokeDasharray="3 3"
                  shapeRendering="crispEdges"
                />
              ))}

              {/* Active column and the columns that share its weights */}
              {siblings.map((visit, index) => (
                <rect key={index} className="glide" data-instant={instant} x={0} y={0} width={layout.cell} height={height} fill="#0ea5e9" opacity={0.07} style={columnAt(visit)} />
              ))}
              {active !== null ? (
                <rect className="glide" data-instant={instant} x={0} y={0} width={layout.cell} height={height} fill={INK[900]} opacity={0.06} style={columnAt(active)} />
              ) : null}
              {selected !== null ? (
                <line
                  x1={layout.cells[selected].cx}
                  x2={layout.cells[selected].cx}
                  y1={0}
                  y2={height}
                  stroke={INK[900]}
                  strokeWidth={1}
                  shapeRendering="crispEdges"
                />
              ) : null}

              {/* Reference lines */}
              {referenceLines.map((reference) => {
                const scale = scaleFor(reference.axis)
                if (!scale) return null
                const y = scale(reference.value)
                const color = reference.color ?? INK[500]
                return (
                  <line key={`${reference.axis}-${reference.label}`} x1={0} x2={plotWidth} y1={y} y2={y} stroke={color} strokeWidth={1} strokeDasharray="4 3" />
                )
              })}

              {/* Bars first, then intervals, lines and dots */}
              {series.map((entry) => {
                const scale = scaleFor(entry.axis)
                if (!scale || entry.kind !== 'bars') return null
                const zero = scale(Math.max(0, scale.domain()[0]))
                return (
                  <g key={entry.id}>
                    {entry.values.map((value, visit) => {
                      if (value === null) return null
                      const y = scale(value)
                      const barWidth = Math.max(2, layout.cell - 4)
                      return (
                        <rect
                          key={visit}
                          className="chart-bar grow-y"
                          style={cssVars({ '--i': visit, '--grow-origin': value < 0 ? 'top' : 'bottom' })}
                          x={layout.cells[visit].cx - barWidth / 2}
                          y={Math.min(y, zero)}
                          width={barWidth}
                          height={Math.abs(zero - y)}
                          rx={1.5}
                          fill={entry.color}
                          opacity={visit === active ? 0.85 : 0.5}
                        />
                      )
                    })}
                  </g>
                )
              })}

              <g className="draw-x">
                {series.map((entry) => {
                  const scale = scaleFor(entry.axis)
                  if (!scale || !entry.ci || entry.kind === 'bars') return null
                  const band = area<readonly [number, number] | null>()
                    .defined((interval) => interval !== null)
                    .x((_, visit) => layout.cells[visit].cx)
                    .y0((interval) => scale(interval?.[0] ?? 0))
                    .y1((interval) => scale(interval?.[1] ?? 0))([...entry.ci])
                  return band ? <path key={`${entry.id}-ci`} d={band} fill={entry.color} opacity={0.14} className="chart-morph" /> : null
                })}

                {series.map((entry) => {
                  const scale = scaleFor(entry.axis)
                  if (!scale || entry.kind === 'bars') return null
                  const points = entry.values.map((value, visit) => ({ visit, value }))
                  const path =
                    entry.kind === 'dots'
                      ? null
                      : line<{ visit: number; value: number | null }>()
                          .defined((point) => point.value !== null)
                          .x((point) => layout.cells[point.visit].cx)
                          .y((point) => scale(point.value ?? 0))(points)
                  return (
                    <g key={entry.id}>
                      {path ? (
                        <path
                          d={path}
                          fill="none"
                          stroke={entry.color}
                          strokeWidth={entry.strokeWidth ?? 1.75}
                          strokeLinejoin="round"
                          strokeLinecap="round"
                          strokeDasharray={entry.dashed ? '4 3' : undefined}
                          className="chart-morph"
                        />
                      ) : null}
                      {points.map((point) => {
                        if (point.value === null) return null
                        const isActive = point.visit === active
                        if (entry.noDots && !isActive) return null
                        return (
                          <circle
                            key={point.visit}
                            cx={layout.cells[point.visit].cx}
                            cy={scale(point.value)}
                            r={isActive ? 3.5 : 2}
                            fill={isActive ? entry.color : '#ffffff'}
                            stroke={entry.color}
                            strokeWidth={1.25}
                            className="chart-morph"
                          />
                        )
                      })}
                    </g>
                  )
                })}
              </g>

              {/* Reference labels sit above the series, on a white halo, so a line can cross them */}
              {referenceLines.map((reference) => {
                const scale = scaleFor(reference.axis)
                if (!scale) return null
                return (
                  <text
                    key={`label-${reference.axis}-${reference.label}`}
                    x={reference.labelAt === 'start' ? 4 : plotWidth - 4}
                    y={scale(reference.value) - 5}
                    textAnchor={reference.labelAt === 'start' ? 'start' : 'end'}
                    fontSize={10}
                    fill={reference.color ?? INK[600]}
                    stroke="#ffffff"
                    strokeWidth={4}
                    strokeLinejoin="round"
                    style={{ fontFamily: 'var(--font-sans)', paintOrder: 'stroke' }}
                  >
                    {reference.label}
                  </text>
                )
              })}

              {/* Axes */}
              {yLeft?.ticks(left?.ticks ?? 5).map((tick) => (
                <text key={tick} x={-8} y={yLeft(tick)} dy="0.32em" textAnchor="end" fontSize={10} fill={left?.color ?? INK[500]}>
                  {leftFormat(tick)}
                </text>
              ))}
              {yRight?.ticks(right?.ticks ?? 5).map((tick) => (
                <text key={tick} x={plotWidth + 8} y={yRight(tick)} dy="0.32em" textAnchor="start" fontSize={10} fill={right?.color ?? INK[500]}>
                  {rightFormat(tick)}
                </text>
              ))}

              <rect
                x={0}
                y={0}
                width={plotWidth}
                height={height}
                fill="transparent"
                onMouseMove={onMove}
                onMouseLeave={() => setHover(null)}
                onClick={onSelect && hovered !== null ? () => onSelect(hovered) : undefined}
                style={{ cursor: onSelect ? 'pointer' : 'default' }}
              />
            </g>
          </svg>

          {hideRail ? null : (
            <div style={{ marginLeft, width: plotWidth }}>
              <VisitRail
                layout={layout}
                size="lg"
                fill={railFill}
                enabled={railEnabled}
                selected={selected}
                hovered={hovered}
                onHover={setHover}
                onSelect={onSelect}
                showLayers
                showSiblings
                ariaLabel="Visits 0 to 47"
              />
            </div>
          )}

          {hovered !== null && tooltip ? (
            <HoverCard
              // A card that changes side is mounted again, so it fades in there and does not cross the pointer.
              key={layout.cells[hovered].cx + marginLeft + 14 + TOOLTIP_WIDTH > width ? 'left' : 'right'}
              x={
                layout.cells[hovered].cx + marginLeft + 14 + TOOLTIP_WIDTH > width
                  ? layout.cells[hovered].cx + marginLeft - 14 - TOOLTIP_WIDTH
                  : layout.cells[hovered].cx + marginLeft + 14
              }
              y={(hideLegend ? 0 : 22) + MARGIN.top + 6}
              instant={instant}
            >
              <VisitTooltipHeader visit={hovered} />
              {tooltip(hovered)}
            </HoverCard>
          ) : null}
        </>
      ) : (
        <div style={{ height: MARGIN.top + height + MARGIN.bottom + (hideRail ? 0 : 60) }} />
      )}
    </div>
  )
}
