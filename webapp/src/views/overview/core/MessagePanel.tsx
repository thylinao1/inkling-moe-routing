import type { CoreLayer } from '../../../data/types'
import { ACCENT, INK, PASS_TEXT } from '../../../lib/colors'
import { fmt, fmtPct, fmtSigned, layerTag } from '../../../lib/format'
import { CORE_START_LAYER } from '../../../lib/visits'
import { LegendItem, Panel } from '../../../ui'
import { ColumnPlot, useColumnHover, type ColumnHoverState, type PlotColumn } from '../ColumnPlot'
import { spreadLabels, verticalScale } from '../scales'
import { LayerCard, LayerFrame, LayerLine, type LayerSeries } from './LayerFrame'
import { convergenceReadings, describeLayer, layerLayout, readingWithCi, TRANSITIONS, type LayerReading } from './layerLayout'

const HEIGHT = 244
const MARGIN = { top: 10, right: 4, bottom: 22, left: 34 }
const TICKS = 4
const DOT_RADIUS = 2.25
/** The loop entry layer, marked in every panel. */
const MARKED_LAYER = CORE_START_LAYER
const MARK_LABEL_OFFSET = 13
const MARK_LABEL_GAP = 12
const PAIRS = [TRANSITIONS.p12, TRANSITIONS.p23] as const
const PAIR_TEXT = [PASS_TEXT[2], PASS_TEXT[3]] as const

interface MessageMeasure {
  id: string
  title: string
  description: string
  /** P1→P2 and P2→P3. */
  read: (layer: CoreLayer) => readonly [number, number]
  readCi?: (layer: CoreLayer) => readonly [readonly [number, number], readonly [number, number]]
  format: (value: number) => string
  tick: (value: number) => string
}

const MEASURES: readonly MessageMeasure[] = [
  {
    id: 'cosine',
    title: 'Direction match',
    description: 'cosine with router-score shift',
    read: (layer) => [layer.msg_cos_p1_p2, layer.msg_cos_p2_p3],
    readCi: (layer) => [layer.msg_cos_p1_p2_ci95, layer.msg_cos_p2_p3_ci95],
    format: (value) => fmtSigned(value, 3),
    tick: (value) => fmt(value, 1),
  },
  {
    id: 'r2',
    title: 'Variance explained',
    description: 'R² of router-score shift',
    read: (layer) => [layer.msg_r2_p1_p2, layer.msg_r2_p2_p3],
    format: (value) => fmt(value, 3),
    tick: (value) => fmt(value, 1),
  },
  {
    id: 'flips',
    title: 'Switches reversed',
    description: 'when signal is removed',
    read: (layer) => [layer.msg_flip_reverted_frac_p1_p2, layer.msg_flip_reverted_frac_p2_p3],
    format: (value) => fmtPct(value, 1),
    tick: (value) => fmtPct(value, 0),
  },
]

function messageReadings(layer: CoreLayer): LayerReading[] {
  return MEASURES.flatMap((measure) =>
    PAIRS.map((pair, index) => {
      const value = measure.read(layer)[index]
      const interval = measure.readCi?.(layer)[index]
      return {
        key: `${measure.id}-${pair.key}`,
        label: `${measure.title} ${pair.label}`,
        value: interval ? readingWithCi(value, interval) : measure.format(value),
        color: pair.color,
      }
    }),
  )
}

function measureSeries(measure: MessageMeasure, layers: readonly CoreLayer[]): LayerSeries[] {
  const { readCi } = measure
  return PAIRS.map((pair, index) => ({
    key: pair.key,
    color: pair.color,
    values: layers.map((layer) => measure.read(layer)[index]),
    ci: readCi ? layers.map((layer) => readCi(layer)[index]) : undefined,
  }))
}

interface MeasurePlotProps {
  measure: MessageMeasure
  layers: readonly CoreLayer[]
  pinnedLayer: number | null
  state: ColumnHoverState
  pointerOnly: boolean
  entrance: boolean
}

function MeasurePlot({ measure, layers, pinnedLayer, state, pointerOnly, entrance }: MeasurePlotProps) {
  const series = measureSeries(measure, layers)
  const ids = layers.map((layer) => layer.physical_layer)
  const scaleValues = series.flatMap((entry) => [...entry.values, ...(entry.ci ?? []).flat()])
  const columns = (width: number): PlotColumn[] =>
    layerLayout(width, ids).columns.map((column) => {
      const layer = layers[column.index]
      return { key: column.layer, x: column.x, width: column.width, label: describeLayer(layer, [...messageReadings(layer), ...convergenceReadings(layer)]) }
    })
  return (
    <Panel label={measure.title} bodyClassName="px-1! pt-0! pb-2!">
      <p className="mb-1.5 truncate text-center text-mini text-slate-500">{measure.description}</p>
      <ColumnPlot
        height={HEIGHT}
        margin={MARGIN}
        ariaLabel={`${measure.title} ${measure.description}, core layers L6 to L17, P1→P2 and P2→P3`}
        columns={columns}
        state={state}
        pointerOnly={pointerOnly}
      >
        {({ width, height }) => {
          const layout = layerLayout(width, ids)
          const scale = verticalScale(scaleValues, height, { ticks: TICKS, zero: true })
          const marked = layout.columns.find((column) => column.layer === MARKED_LAYER)
          const markedValues = marked ? series.map((entry) => entry.values[marked.index]) : []
          const labelY = spreadLabels(markedValues.map((value) => scale(value)), MARK_LABEL_GAP)
          return (
            <>
              <LayerFrame
                layout={layout}
                scale={scale}
                width={width}
                height={height}
                ticks={TICKS}
                format={measure.tick}
                pinnedLayer={pinnedLayer}
                hoveredIndex={state.hover?.index ?? null}
              />
              {marked ? <rect x={marked.x} width={marked.width} height={height} fill={ACCENT.border} opacity={0.35} /> : null}
              <line x1={0} x2={width} y1={scale(0)} y2={scale(0)} stroke={INK[400]} strokeWidth={1} shapeRendering="crispEdges" />
              {series.map((entry) => (
                <LayerLine key={entry.key} series={entry} layout={layout} scale={scale} dotRadius={DOT_RADIUS} entrance={entrance} />
              ))}
              {marked
                ? markedValues.map((value, index) => (
                    <text
                      key={PAIRS[index].key}
                      x={marked.cx + MARK_LABEL_OFFSET}
                      y={labelY[index]}
                      dy="0.32em"
                      fontSize={10}
                      fontWeight={600}
                      fill={PAIR_TEXT[index]}
                      stroke={INK[100]}
                      strokeWidth={3}
                      paintOrder="stroke"
                    >
                      {measure.format(value)}
                    </text>
                  ))
                : null}
            </>
          )
        }}
      </ColumnPlot>
    </Panel>
  )
}

/** Three small multiples of how W_gate @ mlp_message relates to the router-logit change. */
export function MessagePanel({ layers, pinnedLayer, entrance }: { layers: readonly CoreLayer[]; pinnedLayer: number | null; entrance: boolean }) {
  const state = useColumnHover()
  const hoveredLayer = state.hover ? layers[state.hover.index] : undefined
  return (
    <div ref={state.containerRef} className="relative">
      <div className="mb-3 flex flex-wrap items-center gap-x-4 gap-y-1">
        {PAIRS.map((pair) => (
          <LegendItem key={pair.key} color={pair.color}>
            {pair.label}
          </LegendItem>
        ))}
        <LegendItem color={ACCENT.border} shape="square">
          Loop entry <span className="num">{layerTag(MARKED_LAYER)}</span>
        </LegendItem>
      </div>
      <div className="grid gap-3 sm:grid-cols-3">
        {MEASURES.map((measure, index) => (
          <MeasurePlot key={measure.id} measure={measure} layers={layers} pinnedLayer={pinnedLayer} state={state} pointerOnly={index > 0} entrance={entrance} />
        ))}
      </div>
      {state.hover && hoveredLayer ? <LayerCard hover={state.hover} layer={hoveredLayer} readings={messageReadings(hoveredLayer)} /> : null}
    </div>
  )
}
