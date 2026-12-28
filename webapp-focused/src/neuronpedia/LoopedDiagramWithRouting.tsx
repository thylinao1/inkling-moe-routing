// Drop-in upgrade to Neuronpedia's 48-layer looped-transformer diagram
// (apps/webapp/app/[modelId]/looped-transformer-diagram.tsx).
// Preserves the exact Prelude / 3-Pass Staggered Blocks / Coda geometry and curved
// block-attention arrows while adding a 3-mode color toggle (Explanation Score,
// Routing Spread, Active Experts) and click-to-inspect for all 48 visits.

import { Repeat } from 'lucide-react'
import { Fragment, useMemo, useState } from 'react'
import {
  buildDiagramShades,
  fmtNum,
  fmtPct,
  INKLING_LAYERS,
  visitCoord,
  visitMeta,
} from './format'
import { InfoTip } from './InfoTip'
import type { DiagramColorMode, MoeVisitSummary } from './types'

const LAYERS_PER_BLOCK = 6
const FIRST_LOOPED = 6
const FIRST_CODA = 42
const LAST_LAYER = 47
const LAST_PRELUDE = 5
const ALL_LAYERS = [...INKLING_LAYERS.before, ...INKLING_LAYERS.passes.flat(), ...INKLING_LAYERS.after]

// Compact pixel-locked coordinates matching upstream Neuronpedia proportions (784 x 420)
const CELL = 36
const CELL_STEP = CELL + 2
const BLOCK_PAD = 6
const BLOCK_W = LAYERS_PER_BLOCK * CELL_STEP - 2 + 2 * BLOCK_PAD // 238
const BLOCK_H = CELL + 2 * BLOCK_PAD // 48
const BLOCK_GAP = 32
const SECOND_DROP = 32
const PASS_H = SECOND_DROP + BLOCK_H // 80
const PASS_GAP = 54
const PASS_TOPS = [0, 1, 2].map((p) => 34 + p * (PASS_H + PASS_GAP)) // 34, 168, 302
const LOOP_BOTTOM_PAD = 20
const LOOP_H = PASS_TOPS[2] + PASS_H + LOOP_BOTTOM_PAD // 402
const SIDE_W = CELL + 2 * BLOCK_PAD // 48
const SIDE_H = BLOCK_W // 238
const SIDE_LABEL_H = 22
const SIDE_TOP = (LOOP_H - SIDE_H + SIDE_LABEL_H) / 2
const LOOP_LEFT = SIDE_W + 62 // 110
const FIRST_BLOCK_LEFT = LOOP_LEFT + 50 // 160
const SECOND_BLOCK_LEFT = FIRST_BLOCK_LEFT + BLOCK_W + BLOCK_GAP // 430
const LOOP_WIDTH = SECOND_BLOCK_LEFT + BLOCK_W + 12 - LOOP_LEFT // 570
const CODA_LEFT = LOOP_LEFT + LOOP_WIDTH + 56 // 736
const CODA_CENTER_X = CODA_LEFT + SIDE_W / 2
const CODA_BOTTOM = SIDE_TOP + SIDE_H
const DIAGRAM_W = CODA_LEFT + SIDE_W // 784
const DIAGRAM_H = LOOP_H + 18 // 420
const ARROW_HEAD = 6.5
const TIP_GAP = 3

type Point = [number, number]
type Curve = [Point, Point, Point, Point]

function layersReading(layer: number): number[] {
  if (layer === LAST_LAYER) return []
  if ((layer + 1) % LAYERS_PER_BLOCK !== 0) return [layer + 1]
  if (layer === LAST_PRELUDE) return [...INKLING_LAYERS.passes.flat(), ...INKLING_LAYERS.after]
  const pass = INKLING_LAYERS.passes.findIndex((ls) => (ls as readonly number[]).includes(layer))
  const laterInPass = INKLING_LAYERS.passes[pass].filter((o) => o > layer)
  return [...laterInPass, ...(INKLING_LAYERS.passes[pass + 1] ?? INKLING_LAYERS.after)]
}

function layersReadBy(layer: number): number[] {
  return ALL_LAYERS.filter((o) => layersReading(o).includes(layer))
}

function cellCenter(layer: number): Point {
  const mid = BLOCK_PAD + CELL / 2
  if (layer < FIRST_LOOPED || layer >= FIRST_CODA) {
    const isPrelude = layer < FIRST_LOOPED
    const pos = layer % LAYERS_PER_BLOCK
    const row = isPrelude ? pos : LAYERS_PER_BLOCK - 1 - pos
    return [(isPrelude ? 0 : CODA_LEFT) + mid, SIDE_TOP + mid + row * CELL_STEP]
  }
  const block = Math.floor((layer - FIRST_LOOPED) / LAYERS_PER_BLOCK)
  const isSecond = block % 2 === 1
  return [
    (isSecond ? SECOND_BLOCK_LEFT : FIRST_BLOCK_LEFT) + mid + (layer % LAYERS_PER_BLOCK) * CELL_STEP,
    PASS_TOPS[Math.floor(block / 2)] + (isSecond ? SECOND_DROP : 0) + mid,
  ]
}

function cellEdge(layer: number, side: 'top' | 'bottom' | 'right'): Point {
  const [x, y] = cellCenter(layer)
  if (side === 'right') return [x + CELL / 2, y]
  return [x, y + (side === 'top' ? -CELL / 2 : CELL / 2)]
}

function mix(a: Point, b: Point, t: number): Point {
  return [a[0] + (b[0] - a[0]) * t, a[1] + (b[1] - a[1]) * t]
}

function curveUntil([a, b, c, d]: Curve, t: number): Curve {
  const ab = mix(a, b, t)
  const bc = mix(b, c, t)
  const abc = mix(ab, bc, t)
  return [a, ab, abc, mix(abc, mix(bc, mix(c, d, t), t), t)]
}

function curvePath([a, b, c, d]: Curve): string {
  return `M ${a[0].toFixed(1)} ${a[1].toFixed(1)} C ${b[0].toFixed(1)} ${b[1].toFixed(1)} ${c[0].toFixed(1)} ${c[1].toFixed(1)} ${d[0].toFixed(1)} ${d[1].toFixed(1)}`
}

function levelCurve(from: Point, to: Point, bend = 0.65): Curve {
  const reach = (to[0] - from[0]) * bend
  return [from, [from[0] + reach, from[1]], [to[0] - reach, to[1]], to]
}

function Arrow({ curve }: { curve: Curve }) {
  const tip = curve[3]
  let before = 0
  let after = 1
  for (let i = 0; i < 18; i += 1) {
    const t = (before + after) / 2
    const [x, y] = curveUntil(curve, t)[3]
    if (Math.hypot(tip[0] - x, tip[1] - y) > ARROW_HEAD) before = t
    else after = t
  }
  const line = curveUntil(curve, before)
  const base = line[3]
  const hw: Point = [(tip[1] - base[1]) * 0.42, (base[0] - tip[0]) * 0.42]
  const pts = `${tip[0].toFixed(1)},${tip[1].toFixed(1)} ${(base[0] + hw[0]).toFixed(1)},${(base[1] + hw[1]).toFixed(1)} ${(base[0] - hw[0]).toFixed(1)},${(base[1] - hw[1]).toFixed(1)}`
  return (
    <>
      <path d={curvePath(line)} />
      <polygon points={pts} fill="currentColor" stroke="none" />
    </>
  )
}

function StraightArrow({ from, to }: { from: Point; to: Point }) {
  return <Arrow curve={[from, mix(from, to, 1 / 3), mix(from, to, 2 / 3), to]} />
}

const LAST_PASS = INKLING_LAYERS.passes[2]
const CODA_SOURCES = [
  { layer: LAST_PASS[2 * LAYERS_PER_BLOCK - 1], landingOffset: -12 },
  { layer: LAST_PASS[LAYERS_PER_BLOCK - 1], landingOffset: 0, runY: LOOP_H - LOOP_BOTTOM_PAD / 2 },
  { layer: LAST_PRELUDE, landingOffset: 12, runY: LOOP_H + 12 },
]

function codaStart({ layer, runY }: (typeof CODA_SOURCES)[number]): { run: string; start: Point } {
  if (runY === undefined) return { run: '', start: cellEdge(layer, 'right') }
  const from = cellEdge(layer, 'bottom')
  const drop = runY - from[1]
  const runStart: Point = [from[0] + 75, runY]
  const start: Point = [CODA_LEFT - 48, runY]
  return {
    run: `${curvePath([from, [from[0], from[1] + drop * 0.75], [from[0] + 22, runY], runStart])} L ${start[0].toFixed(1)} ${start[1].toFixed(1)}`,
    start,
  }
}

function PreludeToPass({ passTop }: { passTop: number }) {
  const from = cellEdge(LAST_PRELUDE, 'right')
  const curveEndX = LOOP_LEFT - 5
  return (
    <>
      {[
        { y: passTop + BLOCK_H / 2, left: FIRST_BLOCK_LEFT },
        { y: passTop + SECOND_DROP + BLOCK_H / 2 + 7, left: SECOND_BLOCK_LEFT },
      ].map(({ y, left }) => (
        <Fragment key={y}>
          <path d={curvePath(levelCurve(from, [curveEndX, y]))} />
          <StraightArrow from={[curveEndX, y]} to={[left - TIP_GAP, y]} />
        </Fragment>
      ))}
    </>
  )
}

function PassToPass({ pass }: { pass: number }) {
  const ls = INKLING_LAYERS.passes[pass]
  const nextTop = PASS_TOPS[pass + 1]
  const targets = [
    { x: FIRST_BLOCK_LEFT + BLOCK_W / 2, y: nextTop - TIP_GAP },
    { x: SECOND_BLOCK_LEFT + BLOCK_W / 2, y: nextTop + SECOND_DROP - TIP_GAP },
  ]
  return (
    <>
      {[
        { layer: ls[LAYERS_PER_BLOCK - 1], offset: -7 },
        { layer: ls[2 * LAYERS_PER_BLOCK - 1], offset: 7 },
      ].flatMap(({ layer, offset }) =>
        targets.map((target) => {
          const from = cellEdge(layer, 'bottom')
          const to: Point = [target.x + offset, target.y]
          const reach = (to[1] - from[1]) * 0.55
          const lean = Math.max(-14, Math.min(14, (from[0] - to[0]) * 0.1))
          return (
            <Arrow
              key={`${layer}-${target.x}`}
              curve={[from, [from[0], from[1] + reach], [to[0] + lean, to[1] - reach], to]}
            />
          )
        }),
      )}
    </>
  )
}

function HoverArrow({ source, target }: { source: number; target: number }) {
  if (layersReading(source).length === 1) {
    const from = cellCenter(source)
    const to = cellCenter(source + 1)
    const len = Math.hypot(to[0] - from[0], to[1] - from[1])
    const edge = CELL / 2 / Math.max(Math.abs(to[0] - from[0]), Math.abs(to[1] - from[1]))
    return <StraightArrow from={mix(from, to, edge)} to={mix(from, to, 1 - 9 / len)} />
  }
  if (target >= FIRST_CODA) {
    const cs = CODA_SOURCES.find((s) => s.layer === source)
    if (!cs) return null
    const { run, start } = codaStart(cs)
    const [x, y] = cellCenter(target)
    const laneX = CODA_LEFT - 9 - 5 * (target - FIRST_CODA)
    return (
      <>
        {run ? <path d={run} /> : null}
        <Arrow curve={[start, [laneX, start[1]], [laneX, y], [x - CELL / 2 - 1, y]]} />
      </>
    )
  }
  if (source === LAST_PRELUDE) {
    const from = cellEdge(LAST_PRELUDE, 'right')
    const [tx, ty] = cellEdge(target, 'bottom')
    const pass = Math.floor((target - FIRST_LOOPED) / 12)
    const pos = (target - FIRST_LOOPED) % 12
    const laneY = PASS_TOPS[pass] + BLOCK_H + 5 + pos * 4.2
    const laneX = FIRST_BLOCK_LEFT - 5
    return (
      <>
        <path d={curvePath(levelCurve(from, [laneX, laneY], 0.55))} />
        <Arrow curve={[[laneX, laneY], [tx - (tx - laneX) * 0.4, laneY], [tx, laneY], [tx, ty + 1]]} />
      </>
    )
  }
  const samePass = visitMeta(source).passNum === visitMeta(target).passNum
  const from = cellEdge(source, samePass ? 'right' : 'bottom')
  const [x, topY] = cellEdge(target, 'top')
  const to: Point = [x, topY - 1]
  const dx = to[0] - from[0]
  const dy = to[1] - from[1]
  const farness = (dx > 0 ? target % 6 : 5 - (target % 6)) / 5
  const curve: Curve = samePass
    ? [from, [from[0] + dx * 0.35, from[1] - 5 - 18 * farness], [to[0] - 6, to[1] - 16 - 18 * farness], to]
    : [from, [from[0] + dx * 0.2, from[1] + dy * (0.42 - 0.18 * farness)], [to[0] - dx * 0.06, to[1] - dy * (0.38 + 0.26 * farness)], to]
  return <Arrow curve={curve} />
}

const COLOR_MODES: readonly { key: DiagramColorMode; label: string; description: string }[] = [
  {
    key: 'explanation',
    label: 'Explanation Score',
    description:
      'Neuronpedia average explanation score across all 14M positive and negative neuron labels (higher scores appear in green, lower in pink).',
  },
  {
    key: 'entropy',
    label: 'Routing Spread',
    description:
      'Shows how narrowly or broadly each visit spreads tokens across its 128 experts. Green means tokens focus on fewer experts, which tends to happen later in each 6-layer block where neurons are also easier to explain.',
  },
  {
    key: 'active_experts',
    label: 'Active Experts',
    description:
      'Effective number of active experts out of 128. Loop exit Layer 17 collapses to universal hubs on Pass 1 (19.6) and Pass 2 (27.7) before expanding on Pass 3 (93.2).',
  },
]

const BLOCK_POS_LABELS = ['Block start', 'Pos 1', 'Pos 2', 'Pos 3', 'Penultimate', 'Full attn'] as const

function BlockSawtoothInset({
  visits,
  activePos,
}: {
  visits: readonly MoeVisitSummary[]
  activePos: number | null
}) {
  const points = useMemo(() => {
    const core = visits.filter((v) => v.pass_num > 0)
    return [0, 1, 2, 3, 4, 5].map((pos) => {
      const group = core.filter((v) => v.pos_in_block === pos)
      const n = Math.max(1, group.length)
      const entropy = group.reduce((s, v) => s + v.entropy_sigmoid_mean, 0) / n
      const explanation = group.reduce((s, v) => s + v.pooled_jev_mean, 0) / n
      return { pos, label: BLOCK_POS_LABELS[pos], entropy, explanation }
    })
  }, [visits])

  const entLo = Math.min(...points.map((p) => p.entropy))
  const entHi = Math.max(...points.map((p) => p.entropy))
  const expLo = Math.min(...points.map((p) => p.explanation))
  const expHi = Math.max(...points.map((p) => p.explanation))

  const w = 600
  const h = 56
  const padY = 8
  const xOf = (i: number) => ((i + 0.5) / 6) * w
  const yEnt = (v: number) => padY + (1 - (v - entLo) / Math.max(1e-6, entHi - entLo)) * (h - 2 * padY)
  const yExp = (v: number) => padY + (1 - (v - expLo) / Math.max(1e-6, expHi - expLo)) * (h - 2 * padY)

  const entPath = points.map((p, i) => `${i === 0 ? 'M' : 'L'}${xOf(i).toFixed(1)},${yEnt(p.entropy).toFixed(1)}`).join(' ')
  const expPath = points.map((p, i) => `${i === 0 ? 'M' : 'L'}${xOf(i).toFixed(1)},${yExp(p.explanation).toFixed(1)}`).join(' ')

  return (
    <div
      data-testid="block-sawtooth-inset"
      className="mt-3 rounded-lg border border-sky-200/80 bg-sky-50/40 px-3.5 py-2.5"
    >
      <div className="flex flex-wrap items-center justify-between gap-2 text-[11px]">
        <span className="font-semibold text-slate-800">
          Pattern inside each 6-layer block (averaged across the 6 looped blocks)
        </span>
        <div className="flex items-center gap-3 text-slate-600">
          <span className="inline-flex items-center gap-1">
            <span className="inline-block h-0.5 w-3.5 bg-slate-900" />
            <span>Routing spread (drops)</span>
            <InfoTip
              label="What is routing spread?"
              align="right"
              text="Measures how evenly tokens spread across all 128 experts at a visit. Lower means the router narrows down to fewer, more specialized experts."
            />
          </span>
          <span className="inline-flex items-center gap-1 text-emerald-800">
            <span className="inline-block h-0.5 w-3.5 bg-emerald-600" />
            <span>Explanation score (rises)</span>
            <InfoTip
              label="What is explanation score?"
              align="right"
              text="Neuronpedia's average accuracy score for automatic neuron descriptions at that visit. Higher means neurons have clearer, more predictable meanings."
            />
          </span>
        </div>
      </div>

      <div className="relative mt-1.5 h-14 w-full">
        <svg
          viewBox={`0 0 ${w} ${h}`}
          preserveAspectRatio="none"
          role="img"
          aria-label="Average routing spread and explanation score across the 6 positions of each looped block"
          className="h-full w-full overflow-visible"
        >
          <line
            x1={xOf(0)}
            x2={xOf(5)}
            y1={padY}
            y2={padY}
            stroke="#cbd5e1"
            strokeDasharray="2 3"
            vectorEffect="non-scaling-stroke"
          />
          <line
            x1={xOf(0)}
            x2={xOf(5)}
            y1={h - padY}
            y2={h - padY}
            stroke="#cbd5e1"
            strokeDasharray="2 3"
            vectorEffect="non-scaling-stroke"
          />
          <path
            d={entPath}
            fill="none"
            stroke="#0f172a"
            strokeWidth={2}
            strokeLinejoin="round"
            vectorEffect="non-scaling-stroke"
          />
          <path
            d={expPath}
            fill="none"
            stroke="#059669"
            strokeWidth={2}
            strokeLinejoin="round"
            vectorEffect="non-scaling-stroke"
          />
        </svg>
        {points.map((p, i) => {
          const leftPct = `${((i + 0.5) / 6) * 100}%`
          const isCurrent = activePos === p.pos
          const dotSize = isCurrent ? 'h-2.5 w-2.5 ring-2 ring-sky-200' : 'h-2 w-2'
          return (
            <Fragment key={p.pos}>
              <span
                aria-hidden="true"
                className={`pointer-events-none absolute -translate-x-1/2 -translate-y-1/2 rounded-full border border-white bg-slate-900 ${dotSize}`}
                style={{ left: leftPct, top: `${(yEnt(p.entropy) / h) * 100}%` }}
              />
              <span
                aria-hidden="true"
                className={`pointer-events-none absolute -translate-x-1/2 -translate-y-1/2 rounded-full border border-white bg-emerald-600 ${dotSize}`}
                style={{ left: leftPct, top: `${(yExp(p.explanation) / h) * 100}%` }}
              />
            </Fragment>
          )
        })}
      </div>

      <div className="mt-1 grid grid-cols-6 gap-1 text-center">
        {points.map((p) => (
          <div
            key={p.pos}
            className={`rounded px-1 py-0.5 text-[10px] ${
              activePos === p.pos ? 'bg-white font-semibold ring-1 ring-sky-300' : ''
            }`}
          >
            <div className="truncate font-medium text-slate-700">{p.label}</div>
            <div className="num text-slate-800">{fmtNum(p.entropy, 2)}</div>
            <div className="num text-emerald-700">{fmtNum(p.explanation, 3)}</div>
          </div>
        ))}
      </div>
    </div>
  )
}

export interface LoopedDiagramWithRoutingProps {
  visits: readonly MoeVisitSummary[]
  selectedVisit: number
  onSelectVisit: (visit: number) => void
  initialMode?: DiagramColorMode
}

export function LoopedDiagramWithRouting({
  visits,
  selectedVisit,
  onSelectVisit,
  initialMode = 'explanation',
}: LoopedDiagramWithRoutingProps) {
  const [mode, setMode] = useState<DiagramColorMode>(initialMode)
  const [hovered, setHovered] = useState<number | null>(null)

  const { shades, gradient, lowLabel, highLabel, legendTitle } = useMemo(
    () => buildDiagramShades(visits, mode),
    [visits, mode],
  )

  const activeModeMeta = COLOR_MODES.find((m) => m.key === mode) ?? COLOR_MODES[0]
  const inspectedVisit = hovered ?? selectedVisit
  const inspected = visits[inspectedVisit] ?? visits[0]

  const renderCell = (layer: number) => {
    const shade = shades[layer]
    const isSelected = selectedVisit === layer
    const isHovered = hovered === layer
    const sameWeights =
      hovered !== null &&
      visitMeta(hovered).isCore &&
      visitMeta(layer).isCore &&
      visitMeta(hovered).layer === visitMeta(layer).layer
    let ring = ''
    if (hovered !== null && layersReading(hovered).includes(layer)) {
      ring = 'ring-2 ring-inset ring-sky-700'
    } else if (hovered !== null && layersReading(layer).includes(hovered)) {
      ring = 'ring-2 ring-inset ring-amber-500'
    } else if (isSelected) {
      ring = 'ring-2 ring-slate-900 ring-offset-1'
    }

    let colorClass = 'text-slate-700'
    let bgStyle: React.CSSProperties | undefined = { backgroundColor: shade?.background ?? '#ffffff' }
    if (isHovered) {
      colorClass = 'bg-sky-700 text-white'
      bgStyle = undefined
    } else if (sameWeights) {
      colorClass = 'bg-sky-500 text-white'
      bgStyle = undefined
    }

    return (
      <button
        key={layer}
        type="button"
        data-visit={layer}
        aria-label={`Visit ${layer}, ${visitCoord(layer)}, ${shade?.note ?? ''}`}
        aria-pressed={isSelected}
        onMouseEnter={() => setHovered(layer)}
        onMouseLeave={() => setHovered(null)}
        onFocus={() => setHovered(layer)}
        onBlur={() => setHovered(null)}
        onClick={() => onSelectVisit(layer)}
        style={{ width: CELL, height: CELL, ...bgStyle }}
        className={`num flex shrink-0 cursor-pointer items-center justify-center rounded text-[11px] font-semibold transition-colors focus-visible:outline-2 focus-visible:outline-offset-1 focus-visible:outline-sky-700 ${colorClass} ${ring}`}
      >
        {layer}
      </button>
    )
  }

  return (
    <section
      id="looped-diagram"
      aria-labelledby="diagram-heading"
      className="rounded-xl border border-slate-200 bg-white p-5 sm:p-6"
    >
      <div className="flex flex-wrap items-start justify-between gap-4">
        <div className="max-w-xl">
          <h2 id="diagram-heading" className="text-lg font-semibold tracking-[-0.015em] text-slate-900">
            48-Layer Looped Diagram &amp; Routing Overlay
          </h2>
          <p className="mt-1 text-sm text-slate-600">{activeModeMeta.description}</p>
        </div>

        {/* 3-mode color toggle */}
        <div
          role="tablist"
          aria-label="Diagram shading metric"
          className="inline-flex rounded-lg border border-slate-200 bg-slate-50 p-0.5"
        >
          {COLOR_MODES.map((m) => (
            <button
              key={m.key}
              type="button"
              role="tab"
              aria-selected={mode === m.key}
              data-color-mode={m.key}
              onClick={() => setMode(m.key)}
              className={`rounded-md px-2.5 py-1.5 text-xs transition-colors ${
                mode === m.key ? 'bg-white font-semibold text-sky-800 shadow-xs' : 'text-slate-600 hover:text-slate-900'
              }`}
            >
              {m.label}
            </button>
          ))}
        </div>
      </div>

      {/* Legend row matching Neuronpedia's LoopedTransformersIntro */}
      <div className="mt-4 flex flex-wrap items-center justify-between gap-3 text-[11px] text-slate-500">
        <span>Hover a visit to trace block connections. Click any of the 48 visits to inspect its 128 experts below.</span>
        <div className="flex flex-wrap items-center gap-4">
          <span className="inline-flex items-center gap-1.5">
            <span className="size-2.5 rounded-xs border border-amber-500 bg-white" />
            Inputs From
          </span>
          <span className="inline-flex items-center gap-1.5">
            <span className="size-2.5 rounded-xs border border-sky-700 bg-white" />
            Outputs To
          </span>
          <span className="inline-flex items-center gap-1.5">
            <span>{lowLabel}</span>
            <span
              aria-hidden
              className="h-3 w-12 rounded border border-slate-200"
              style={{ background: gradient }}
            />
            <span>{highLabel}</span>
            <span className="font-medium text-slate-700">({legendTitle})</span>
          </span>
        </div>
      </div>

      {/* Pixel-locked Neuronpedia 48-layer looped diagram (784 x 420) */}
      <div className="mt-4 overflow-x-auto pb-1">
        <div
          className="relative mx-auto select-none"
          style={{ width: DIAGRAM_W, height: DIAGRAM_H }}
        >
          {/* Prelude column */}
          <div className="absolute flex flex-col items-center" style={{ left: 0, top: SIDE_TOP - SIDE_LABEL_H, width: SIDE_W }}>
            <div className="mb-1 whitespace-nowrap text-[11px] font-medium text-slate-500" style={{ height: SIDE_LABEL_H - 4 }}>
              Prelude
            </div>
            <div className="flex flex-col gap-0.5 rounded-xl bg-slate-200/75" style={{ padding: BLOCK_PAD }}>
              {INKLING_LAYERS.before.map(renderCell)}
            </div>
          </div>

          {/* Looped 3-pass sky box */}
          <div
            className="absolute rounded-xl bg-sky-50/70 border border-sky-100"
            style={{ left: LOOP_LEFT, top: 0, width: LOOP_WIDTH, height: LOOP_H }}
          >
            <div className="flex items-center justify-center gap-1.5 pt-2 text-[11px] font-semibold text-sky-700">
              <Repeat aria-hidden className="size-3.5" />
              Looped Core · Three Passes (Shared Weights L6 to L17)
            </div>

            {INKLING_LAYERS.passes.map((ls, passIdx) => (
              <Fragment key={passIdx}>
                <div
                  className="absolute text-[10px] font-bold tracking-wide text-slate-400 uppercase"
                  style={{ left: 10, top: PASS_TOPS[passIdx] + 2 }}
                >
                  Pass {passIdx + 1}
                </div>
                {/* First 6-layer block of pass */}
                <div
                  className="absolute flex gap-0.5 rounded-xl bg-slate-200/75"
                  style={{
                    left: FIRST_BLOCK_LEFT - LOOP_LEFT,
                    top: PASS_TOPS[passIdx],
                    padding: BLOCK_PAD,
                  }}
                >
                  {ls.slice(0, LAYERS_PER_BLOCK).map(renderCell)}
                </div>
                {/* Second 6-layer block of pass (staggered down) */}
                <div
                  className="absolute flex gap-0.5 rounded-xl bg-slate-200/75"
                  style={{
                    left: SECOND_BLOCK_LEFT - LOOP_LEFT,
                    top: PASS_TOPS[passIdx] + SECOND_DROP,
                    padding: BLOCK_PAD,
                  }}
                >
                  {ls.slice(LAYERS_PER_BLOCK).map(renderCell)}
                </div>
              </Fragment>
            ))}
          </div>

          {/* Coda column (runs bottom to top matching upstream Neuronpedia) */}
          <div className="absolute flex flex-col items-center" style={{ left: CODA_LEFT, top: SIDE_TOP - SIDE_LABEL_H, width: SIDE_W }}>
            <div className="mb-1 whitespace-nowrap text-[11px] font-medium text-slate-500" style={{ height: SIDE_LABEL_H - 4 }}>
              Coda
            </div>
            <div className="flex flex-col-reverse gap-0.5 rounded-xl bg-slate-200/75" style={{ padding: BLOCK_PAD }}>
              {INKLING_LAYERS.after.map(renderCell)}
            </div>
          </div>

          {/* Curved SVG arrows overlay */}
          <svg
            aria-hidden
            fill="none"
            stroke="currentColor"
            strokeWidth={1.15}
            width={DIAGRAM_W}
            height={DIAGRAM_H}
            className="pointer-events-none absolute top-0 left-0"
          >
            <g className={`text-slate-400 transition-opacity ${hovered !== null ? 'opacity-20' : ''}`}>
              {PASS_TOPS.map((passTop, pass) => {
                const lastFirst = INKLING_LAYERS.passes[pass][LAYERS_PER_BLOCK - 1]
                return (
                  <Fragment key={passTop}>
                    <PreludeToPass passTop={passTop} />
                    <Arrow
                      curve={levelCurve(
                        cellEdge(lastFirst, 'right'),
                        [SECOND_BLOCK_LEFT - TIP_GAP, passTop + SECOND_DROP + 14],
                        0.4,
                      )}
                    />
                    {pass < 2 ? <PassToPass pass={pass} /> : null}
                  </Fragment>
                )
              })}
              {CODA_SOURCES.map((source) => {
                const { run, start } = codaStart(source)
                const to: Point = [CODA_CENTER_X + source.landingOffset, CODA_BOTTOM + TIP_GAP]
                return (
                  <Fragment key={source.layer}>
                    {run ? <path d={run} /> : null}
                    <Arrow curve={[start, [to[0] - 12, start[1]], [to[0], start[1] - 8], to]} />
                  </Fragment>
                )
              })}
            </g>

            {hovered !== null ? (
              <>
                <g className="text-sky-700">
                  {layersReading(hovered).map((reader) => (
                    <HoverArrow key={`out-${reader}`} source={hovered} target={reader} />
                  ))}
                </g>
                <g className="text-amber-500">
                  {layersReadBy(hovered).map((src) => (
                    <HoverArrow key={`in-${src}`} source={src} target={hovered} />
                  ))}
                </g>
              </>
            ) : null}
          </svg>
        </div>
      </div>

      {/* Compact 6-position block sawtooth inset when Routing Spread mode is active */}
      {mode === 'entropy' ? (
        <BlockSawtoothInset visits={visits} activePos={inspected?.pos_in_block ?? null} />
      ) : null}

      {/* Live readout bar for hovered / selected visit */}
      {inspected ? (
        <div
          aria-live="polite"
          className="mt-3 flex flex-wrap items-center justify-between gap-3 rounded-lg border border-slate-200 bg-slate-50 px-3.5 py-2.5 text-xs"
        >
          <div className="flex flex-wrap items-center gap-2">
            <span className="num rounded bg-sky-700 px-2 py-0.5 text-[11px] font-semibold text-white">
              {visitCoord(inspected.visit)}
            </span>
            <span className="inline-flex items-center gap-1 text-slate-500">
              <span>
                Block {inspected.unrolled_block}, step {inspected.pos_in_block + 1} of 6
                {inspected.is_full_attention ? ' · Full attention' : ''}
              </span>
              <InfoTip
                label="What is a 6-layer block?"
                align="left"
                text="Layers are grouped into 6-step blocks: steps 1 to 5 use local sliding-window attention and step 6 uses full attention across the whole prompt."
              />
            </span>
          </div>
          <div className="flex flex-wrap items-center gap-3.5 text-slate-700">
            <span className="inline-flex items-center gap-1">
              <span>
                Explanation <strong className="num text-slate-900">{fmtNum(inspected.pooled_jev_mean, 3)}</strong>
              </span>
              <InfoTip
                label="What is Explanation?"
                text="Average Neuronpedia explanation score across neurons in this visit. Higher means clearer, more predictable neuron descriptions."
              />
            </span>
            <span className="inline-flex items-center gap-1">
              <span>
                Spread <strong className="num text-slate-900">{fmtNum(inspected.entropy_sigmoid_mean, 2)}</strong>
              </span>
              <InfoTip
                label="What is Spread?"
                text="How evenly tokens spread across all 128 experts at this visit. Lower means routing focuses on fewer, more specialized experts."
              />
            </span>
            <span className="inline-flex items-center gap-1">
              <span>
                Active <strong className="num text-slate-900">{fmtNum(inspected.marginal_effective_experts, 1)}</strong>/128
              </span>
              <InfoTip
                label="What is Active?"
                text="Effective number of experts sharing token traffic at this visit out of 128. Low numbers mean a few hub experts handle most tokens."
              />
            </span>
            <span className="hidden items-center gap-1 text-slate-600 md:inline-flex">
              <span>
                Top expert:{' '}
                <strong className="num text-slate-900">E{inspected.top_expert.expert}</strong> (
                <span className="num">{fmtPct(inspected.top_expert.rate, 1)}</span>, {inspected.top_expert.summary})
              </span>
              <InfoTip
                label="What is Top expert?"
                align="right"
                text="The single most frequently chosen expert at this visit, with the share of tokens routed through it and its main topic."
              />
            </span>
          </div>
        </div>
      ) : null}
    </section>
  )
}
