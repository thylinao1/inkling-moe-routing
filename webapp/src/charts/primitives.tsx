// Building blocks for the smaller charts (anything that is not a 48-visit plot).
// They share the look of VisitChart: slate hairline grid, 10px mono tick labels, no axis lines.

import type { ScaleLinear } from 'd3-scale'
import { line } from 'd3-shape'
import type { ReactNode } from 'react'
import { INK } from '../lib/colors'
import { fmt } from '../lib/format'
import { useMeasure } from './useMeasure'

export interface Margin {
  top: number
  right: number
  bottom: number
  left: number
}

interface PlotProps {
  /** Total height of the svg in px. */
  height: number
  margin: Margin
  ariaLabel: string
  /** Receives the inner plot size (svg size minus margins). */
  children: (size: { width: number; height: number }) => ReactNode
  className?: string
}

/**
 * Responsive svg that follows the width of its container.
 *
 *   <Plot height={180} margin={{ top: 8, right: 8, bottom: 22, left: 36 }} ariaLabel="...">
 *     {({ width, height }) => { const x = scaleLinear().range([0, width]); return <>...</> }}
 *   </Plot>
 */
export function Plot({ height, margin, ariaLabel, children, className }: PlotProps) {
  const [ref, width] = useMeasure<HTMLDivElement>()
  const innerWidth = Math.max(0, width - margin.left - margin.right)
  const innerHeight = Math.max(0, height - margin.top - margin.bottom)
  return (
    <div ref={ref} className={className} style={{ height }}>
      {width > 0 ? (
        <svg width={width} height={height} role="img" aria-label={ariaLabel} className="block overflow-visible">
          <g transform={`translate(${margin.left}, ${margin.top})`}>{children({ width: innerWidth, height: innerHeight })}</g>
        </svg>
      ) : null}
    </div>
  )
}

interface AxisYProps {
  scale: ScaleLinear<number, number>
  /** Inner plot width, for the grid lines. */
  width: number
  ticks?: number
  format?: (value: number) => string
  side?: 'left' | 'right'
  grid?: boolean
  color?: string
}

/** Tick labels and an optional hairline grid for a vertical linear scale. */
export function AxisY({ scale, width, ticks = 4, format = (value) => fmt(value, 2), side = 'left', grid = true, color = INK[500] }: AxisYProps) {
  return (
    <g>
      {scale.ticks(ticks).map((tick) => {
        const y = scale(tick)
        return (
          <g key={tick}>
            {grid ? <line x1={0} x2={width} y1={y} y2={y} stroke={INK[200]} strokeWidth={1} shapeRendering="crispEdges" /> : null}
            <text x={side === 'left' ? -8 : width + 8} y={y} dy="0.32em" textAnchor={side === 'left' ? 'end' : 'start'} fontSize={10} fill={color}>
              {format(tick)}
            </text>
          </g>
        )
      })}
    </g>
  )
}

interface AxisXProps {
  scale: ScaleLinear<number, number>
  /** Inner plot height: labels are drawn below it. */
  height: number
  ticks?: number
  format?: (value: number) => string
  grid?: boolean
}

/** Tick labels and an optional hairline grid for a horizontal linear scale. */
export function AxisX({ scale, height, ticks = 4, format = (value) => fmt(value, 2), grid = false }: AxisXProps) {
  return (
    <g>
      {scale.ticks(ticks).map((tick) => {
        const x = scale(tick)
        return (
          <g key={tick}>
            {grid ? <line x1={x} x2={x} y1={0} y2={height} stroke={INK[200]} strokeWidth={1} shapeRendering="crispEdges" /> : null}
            <text x={x} y={height + 14} textAnchor="middle" fontSize={10} fill={INK[500]}>
              {format(tick)}
            </text>
          </g>
        )
      })}
    </g>
  )
}

interface CategoryLabelsProps {
  /** Centre x and text of each category. */
  items: readonly { x: number; label: string; emphasis?: boolean }[]
  /** Inner plot height: labels are drawn below it. */
  height: number
}

/** Category labels under a plot, for band-like x positions. */
export function CategoryLabels({ items, height }: CategoryLabelsProps) {
  return (
    <g>
      {items.map((item) => (
        <text
          key={`${item.x}-${item.label}`}
          x={item.x}
          y={height + 14}
          textAnchor="middle"
          fontSize={10}
          fontWeight={item.emphasis ? 600 : 400}
          fill={item.emphasis ? INK[900] : INK[500]}
        >
          {item.label}
        </text>
      ))}
    </g>
  )
}

/** Svg path through [x, y] points. Points with a null y split the line. */
export function pathThrough(points: readonly (readonly [number, number | null])[]): string {
  return (
    line<readonly [number, number | null]>()
      .defined((point) => point[1] !== null)
      .x((point) => point[0])
      .y((point) => point[1] ?? 0)(points as (readonly [number, number | null])[]) ?? ''
  )
}

interface WhiskerProps {
  x: number
  /** Pixel y of the interval ends and of the estimate. */
  yLo: number
  yHi: number
  y: number
  color: string
  /** Dot radius. */
  r?: number
  hollow?: boolean
}

/** An estimate with its interval: a dot on a vertical whisker. */
export function Whisker({ x, yLo, yHi, y, color, r = 3, hollow = false }: WhiskerProps) {
  return (
    <g>
      <line x1={x} x2={x} y1={yLo} y2={yHi} stroke={color} strokeWidth={1.5} strokeLinecap="round" opacity={0.45} />
      <circle cx={x} cy={y} r={r} fill={hollow ? '#ffffff' : color} stroke={color} strokeWidth={1.25} />
    </g>
  )
}
