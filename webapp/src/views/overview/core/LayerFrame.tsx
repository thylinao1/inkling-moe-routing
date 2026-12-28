import type { ScaleLinear } from 'd3-scale'
import { AxisY, CategoryLabels, pathThrough, TooltipRow, Whisker } from '../../../charts'
import type { CoreLayer } from '../../../data/types'
import { INK } from '../../../lib/colors'
import { layerTag } from '../../../lib/format'
import { BLOCK_SIZE, coreLayerVisits, visitInfo } from '../../../lib/visits'
import { HoverCard, type ColumnHover } from '../ColumnPlot'
import { convergenceReadings, layerLabels, type LayerColumn, type LayerGroup, type LayerLayout, type LayerReading } from './layerLayout'

const HOVER_CARD_WIDTH = 272
/** Narrowest band with room for the block number beside its layer range. */
const FULL_BAND_LABEL_WIDTH = 96
const BAND_LABEL_INSET = 4
const BAND_LABEL_BASELINE = 12

/** "Block 2, L6 to L11", or the layer range alone in a narrow band. */
function bandLabel(group: LayerGroup, columns: readonly LayerColumn[]): string {
  const layers = columns.filter((column) => Math.floor(column.index / BLOCK_SIZE) === group.index).map((column) => column.layer)
  const first = layers[0]
  const range = `${layerTag(first)} to ${layerTag(layers[layers.length - 1])}`
  if (group.width < FULL_BAND_LABEL_WIDTH) return range
  return `Block ${visitInfo(coreLayerVisits(first)[0]).unrolledBlock}, ${range}`
}

interface LayerFrameProps {
  layout: LayerLayout
  scale: ScaleLinear<number, number>
  width: number
  height: number
  ticks: number
  format: (value: number) => string
  /** Physical layer of the pinned visit. */
  pinnedLayer: number | null
  hoveredIndex: number | null
  /** Name the block and layers of each band at its top. */
  bandLabels?: boolean
}

/** Group bands, grid, layer labels and the active columns behind a plot over the core layers. */
export function LayerFrame({ layout, scale, width, height, ticks, format, pinnedLayer, hoveredIndex, bandLabels = false }: LayerFrameProps) {
  return (
    <g>
      {layout.groups.map((group) => (
        <rect key={group.index} x={group.x} width={group.width} height={height} rx={4} fill={INK[100]} />
      ))}
      {layout.columns.map((column) =>
        column.layer === pinnedLayer || column.index === hoveredIndex ? (
          <rect key={column.layer} x={column.x} width={column.width} height={height} fill={INK[900]} opacity={column.layer === pinnedLayer ? 0.08 : 0.05} />
        ) : null,
      )}
      <AxisY scale={scale} width={width} ticks={ticks} format={format} />
      {bandLabels
        ? layout.groups.map((group) => (
            <text key={group.index} x={group.x + BAND_LABEL_INSET} y={BAND_LABEL_BASELINE} fontSize={10} fill={INK[500]} style={{ fontFamily: 'var(--font-sans)' }}>
              {bandLabel(group, layout.columns)}
            </text>
          ))
        : null}
      <CategoryLabels items={layerLabels(layout.columns, pinnedLayer)} height={height} />
    </g>
  )
}

export interface LayerSeries {
  key: string
  color: string
  values: readonly number[]
  ci?: readonly (readonly [number, number])[]
  /** Thin line without dots. */
  quiet?: boolean
}

interface LayerLineProps {
  series: LayerSeries
  layout: LayerLayout
  scale: ScaleLinear<number, number>
  dotRadius?: number
  /** Draw the line when it is first seen. Off for a plot that replaces another one. */
  entrance: boolean
}

/** One series over the core layers. */
export function LayerLine({ series, layout, scale, dotRadius = 3, entrance }: LayerLineProps) {
  const points = layout.columns.map((column) => [column.cx, scale(series.values[column.index])] as const)
  return (
    <g className={entrance ? 'draw-x' : undefined}>
      <path
        d={pathThrough(points)}
        fill="none"
        stroke={series.color}
        strokeWidth={series.quiet ? 1.25 : 1.5}
        strokeLinejoin="round"
        opacity={series.quiet ? 1 : 0.55}
      />
      {series.quiet
        ? null
        : layout.columns.map((column) => {
            const y = scale(series.values[column.index])
            const interval = series.ci?.[column.index]
            return interval ? (
              <Whisker key={column.layer} x={column.cx} y={y} yLo={scale(interval[0])} yHi={scale(interval[1])} color={series.color} r={dotRadius} />
            ) : (
              <circle key={column.layer} cx={column.cx} cy={y} r={dotRadius} fill={series.color} />
            )
          })}
    </g>
  )
}

/** Hover card of one core layer: the plotted values, then its convergence test. */
export function LayerCard({ hover, layer, readings }: { hover: ColumnHover; layer: CoreLayer; readings: readonly LayerReading[] }) {
  return (
    <HoverCard hover={hover} width={HOVER_CARD_WIDTH}>
      <p className="mb-1.5 flex items-baseline justify-between border-b border-slate-100 pb-1.5">
        <span className="num text-xs font-semibold text-slate-900">{layerTag(layer.physical_layer)}</span>
        <span className="num text-micro text-slate-500">{layer.visits.map((visit) => `V${visit}`).join(' · ')}</span>
      </p>
      {readings.map((reading) => (
        <TooltipRow key={reading.key} label={reading.label} value={reading.value} color={reading.color} />
      ))}
      <div className="mt-1.5 border-t border-slate-100 pt-1.5">
        <p className="text-micro text-slate-500">Top-8 Jaccard, change between transitions</p>
        {convergenceReadings(layer).map((reading) => (
          <TooltipRow key={reading.key} label={reading.label} value={reading.value} />
        ))}
      </div>
    </HoverCard>
  )
}
