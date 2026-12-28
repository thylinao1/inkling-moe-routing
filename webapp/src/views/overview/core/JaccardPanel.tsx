import type { CiStat, CoreLayer, GlobalConvergence } from '../../../data/types'
import { INK, PASS_TEXT } from '../../../lib/colors'
import { fmt, fmtCi, fmtInt, fmtP } from '../../../lib/format'
import { Panel } from '../../../ui'
import { ColumnPlot, useColumnHover, type PlotColumn } from '../ColumnPlot'
import { spreadLabels, verticalScale } from '../scales'
import { LayerCard, LayerFrame, LayerLine, type LayerSeries } from './LayerFrame'
import { convergenceReadings, describeLayer, layerLayout, readingWithCi, TRANSITIONS, type LayerReading } from './layerLayout'
import { PairShading } from './PairShading'

const HEIGHT = 292
const MARGIN = { top: 8, right: 44, bottom: 22, left: 34 }
const TICKS = 5
const LABEL_GAP = 12
const SKIP_NOTE = 'The thin line compares pass 1 with pass 3 directly. It is drawn without its interval.'
const SKIP = { key: 'p13', label: 'P1→P3', color: INK[400], textColor: INK[500] }

type PlottedSeries = LayerSeries & { label: string; textColor: string }

function jaccardSeries(layers: readonly CoreLayer[]): PlottedSeries[] {
  return [
    {
      ...SKIP,
      quiet: true,
      values: layers.map((layer) => layer.jaccard_p1_p3),
    },
    {
      ...TRANSITIONS.p12,
      textColor: PASS_TEXT[2],
      values: layers.map((layer) => layer.jaccard_p1_p2),
      ci: layers.map((layer) => layer.jaccard_p1_p2_ci95),
    },
    {
      ...TRANSITIONS.p23,
      textColor: PASS_TEXT[3],
      values: layers.map((layer) => layer.jaccard_p2_p3),
      ci: layers.map((layer) => layer.jaccard_p2_p3_ci95),
    },
  ]
}

function jaccardReadings(layer: CoreLayer): LayerReading[] {
  return [
    { ...TRANSITIONS.p12, value: readingWithCi(layer.jaccard_p1_p2, layer.jaccard_p1_p2_ci95) },
    { ...TRANSITIONS.p23, value: readingWithCi(layer.jaccard_p2_p3, layer.jaccard_p2_p3_ci95) },
    { key: SKIP.key, label: SKIP.label, color: SKIP.color, value: readingWithCi(layer.jaccard_p1_p3, layer.jaccard_p1_p3_ci95) },
  ]
}

function CorpusMean({ label, color, stat }: { label: string; color: string; stat: CiStat }) {
  return (
    <div className="border-b border-slate-100 py-2">
      <dt className="flex items-center gap-1.5 text-mini text-slate-500">
        <span aria-hidden className="size-1.5 rounded-full" style={{ background: color }} />
        {label}
      </dt>
      <dd className="num flex items-baseline justify-between gap-2">
        <span className="text-base font-semibold text-slate-900">{fmt(stat.mean, 3)}</span>
        <span className="text-mini text-slate-500">{fmtCi([stat.ci_lo, stat.ci_hi], 3)}</span>
      </dd>
    </div>
  )
}

function CorpusMeans({ convergence }: { convergence: GlobalConvergence }) {
  return (
    <Panel label="Corpus means" className="xl:w-[212px] xl:shrink-0">
      <dl>
        <CorpusMean label={TRANSITIONS.p12.label} color={TRANSITIONS.p12.color} stat={convergence.jacc_p1_p2} />
        <CorpusMean label={TRANSITIONS.p23.label} color={TRANSITIONS.p23.color} stat={convergence.jacc_p2_p3} />
        <CorpusMean label={SKIP.label} color={SKIP.color} stat={convergence.jacc_p1_p3} />
        <div className="flex items-baseline justify-between gap-2 border-b border-slate-100 py-2">
          <dt className="text-mini text-slate-500">Wilcoxon p, P2→P3 vs. P1→P2</dt>
          <dd className="num text-mini font-semibold whitespace-nowrap text-slate-900">{fmtP(convergence.wilcoxon_p)}</dd>
        </div>
      </dl>
      <p className="pt-2 text-mini text-slate-500">
        Means over <span className="num">{fmtInt(convergence.n_prompts)}</span> prompts with 95% intervals.
      </p>
    </Panel>
  )
}

interface JaccardPanelProps {
  layers: readonly CoreLayer[]
  convergence: GlobalConvergence
  pinnedLayer: number | null
  /** Draw the lines when the panel is first seen. */
  entrance: boolean
}

/** Top-8 Jaccard between passes over the core layers, with the corpus means beside it. */
export function JaccardPanel({ layers, convergence, pinnedLayer, entrance }: JaccardPanelProps) {
  const state = useColumnHover()
  const series = jaccardSeries(layers)
  const ids = layers.map((layer) => layer.physical_layer)
  const scaleValues = series.flatMap((entry) => [...entry.values, ...(entry.ci ?? []).flat()])
  const columns = (width: number): PlotColumn[] =>
    layerLayout(width, ids).columns.map((column) => {
      const layer = layers[column.index]
      return { key: column.layer, x: column.x, width: column.width, label: describeLayer(layer, [...jaccardReadings(layer), ...convergenceReadings(layer)]) }
    })
  const hoveredLayer = state.hover ? layers[state.hover.index] : undefined

  return (
    <div className="flex flex-col gap-4 xl:flex-row">
      <Panel label="Mean by core layer" help={SKIP_NOTE} className="flex-1" bodyClassName="px-1.5!">
        <div ref={state.containerRef} className="relative min-w-0">
          <ColumnPlot
            height={HEIGHT}
            margin={MARGIN}
            ariaLabel="Top-8 Jaccard between passes for the core layers L6 to L17"
            columns={columns}
            state={state}
          >
            {({ width, height }) => {
              const layout = layerLayout(width, ids)
              const scale = verticalScale(scaleValues, height, { ticks: TICKS })
              const ends = spreadLabels(series.map((entry) => scale(entry.values.at(-1) ?? 0)), LABEL_GAP)
              return (
                <>
                  <LayerFrame
                    layout={layout}
                    scale={scale}
                    width={width}
                    height={height}
                    ticks={TICKS}
                    format={(value) => fmt(value, 1)}
                    pinnedLayer={pinnedLayer}
                    hoveredIndex={state.hover?.index ?? null}
                    bandLabels
                  />
                  <PairShading
                    layout={layout}
                    scale={scale}
                    first={{ color: TRANSITIONS.p12.color, values: layers.map((layer) => layer.jaccard_p1_p2) }}
                    second={{ color: TRANSITIONS.p23.color, values: layers.map((layer) => layer.jaccard_p2_p3) }}
                  />
                  {series.map((entry, index) => (
                    <g key={entry.key}>
                      <LayerLine series={entry} layout={layout} scale={scale} entrance={entrance} />
                      <text x={width + 4} y={ends[index]} dy="0.32em" fontSize={10} fontWeight={500} fill={entry.textColor}>
                        {entry.label}
                      </text>
                    </g>
                  ))}
                </>
              )
            }}
          </ColumnPlot>
          {state.hover && hoveredLayer ? <LayerCard hover={state.hover} layer={hoveredLayer} readings={jaccardReadings(hoveredLayer)} /> : null}
        </div>
      </Panel>
      <CorpusMeans convergence={convergence} />
    </div>
  )
}
