import type { ScaleLinear } from 'd3-scale'
import { AxisY, pathThrough, TooltipRow } from '../../../charts'
import { INK, median, POSITIVE } from '../../../lib/colors'
import { fmt } from '../../../lib/format'
import { ColumnPlot, HoverCard, useColumnHover, type PlotColumn } from '../ColumnPlot'
import { verticalScale } from '../scales'
import { BlockCapsule, blockCells, CAPSULE_HEIGHT, type BlockCell } from './BlockCapsule'

export interface BlockLine {
  id: string
  label: string
  axis: 'left' | 'right'
  color: string
  digits: number
  /** One value per block position. */
  values: readonly (number | null)[]
  dashed?: boolean
  thin?: boolean
}

const PLOT_HEIGHT = 196
const CAPSULE_TOP = 10
const LABEL_TOP = CAPSULE_TOP + CAPSULE_HEIGHT + 14
const LABEL_LINE = 11
const MARGIN = { top: 8, right: 40, bottom: LABEL_TOP + LABEL_LINE + 4, left: 40 }
const TICKS = 4
/** Narrowest cell that has room for its position name in two lines. */
const MIN_LABEL_CELL = 54

function PositionLabels({ cells, labels, height, highlighted }: { cells: readonly BlockCell[]; labels: readonly string[]; height: number; highlighted: number | null }) {
  const roomy = (cells[0]?.width ?? 0) >= MIN_LABEL_CELL
  return (
    <g>
      {cells.map((cell) => {
        if (!roomy && cell.position !== 0 && cell.position !== cells.length - 1) return null
        const active = cell.position === highlighted
        return (
          <text
            key={cell.position}
            textAnchor="middle"
            fontSize={10}
            fontWeight={active ? 600 : 400}
            fill={active ? INK[900] : INK[500]}
            style={{ fontFamily: 'var(--font-sans)' }}
          >
            {(labels[cell.position] ?? '').split(' ').map((word, row) => (
              <tspan key={word} x={cell.cx} y={height + LABEL_TOP + row * LABEL_LINE}>
                {word}
              </tspan>
            ))}
          </text>
        )
      })}
    </g>
  )
}

function ProfileLine({ line, cells, scale }: { line: BlockLine; cells: readonly BlockCell[]; scale: ScaleLinear<number, number> }) {
  const points = cells.map((cell) => {
    const value = line.values[cell.position] ?? null
    return { position: cell.position, x: cell.cx, y: value === null ? null : scale(value) }
  })
  return (
    <g opacity={line.thin ? 0.75 : 1}>
      <path
        d={pathThrough(points.map((point) => [point.x, point.y] as const))}
        fill="none"
        stroke={line.color}
        strokeWidth={line.thin ? 1.25 : 1.75}
        strokeDasharray={line.dashed ? '4 3' : undefined}
        strokeLinejoin="round"
        strokeLinecap="round"
        className="chart-morph"
      />
      {line.thin
        ? null
        : points.map((point) =>
            point.y === null ? null : (
              <circle key={point.position} cx={point.x} cy={point.y} r={2.5} fill="#ffffff" stroke={line.color} strokeWidth={1.5} className="chart-morph" />
            ),
          )}
    </g>
  )
}

interface BlockPlotProps {
  lines: readonly BlockLine[]
  leftDigits: number
  /** The line whose values tint the capsule. */
  scoreLineId: string
  highlighted: number | null
  positionLabels: readonly string[]
  ariaLabel: string
}

export function BlockPlot({ lines, leftDigits, scoreLineId, highlighted, positionLabels, ariaLabel }: BlockPlotProps) {
  const state = useColumnHover()
  const count = positionLabels.length
  const scores = lines.find((line) => line.id === scoreLineId)?.values ?? []
  const scoreMedian = median(scores.filter((score): score is number => score !== null))
  const axisValues = (axis: BlockLine['axis']): (number | null)[] => lines.filter((line) => line.axis === axis).flatMap((line) => line.values)
  const columns = (width: number): PlotColumn[] =>
    blockCells(width, count).map((cell) => ({
      key: cell.position,
      x: cell.x,
      width: cell.width,
      label: `Position ${cell.position}: ${lines.map((line) => `${line.label} ${fmt(line.values[cell.position], line.digits)}`).join(', ')}`,
    }))
  const hovered = state.hover?.index ?? null

  return (
    <div ref={state.containerRef} className="relative">
      <ColumnPlot height={PLOT_HEIGHT + MARGIN.top + MARGIN.bottom} margin={MARGIN} ariaLabel={ariaLabel} columns={columns} state={state}>
        {({ width, height }) => {
          const cells = blockCells(width, count)
          const left = verticalScale(axisValues('left'), height, { ticks: TICKS })
          const right = verticalScale(axisValues('right'), height, { ticks: TICKS })
          return (
            <>
              <rect width={width} height={height} rx={4} fill={INK[100]} />
              <AxisY scale={left} width={width} ticks={TICKS} format={(value) => fmt(value, leftDigits)} />
              <AxisY scale={right} width={width} ticks={TICKS} side="right" grid={false} color={POSITIVE.text} />
              {cells.map((cell) =>
                cell.position === highlighted || cell.position === hovered ? (
                  <rect key={cell.position} x={cell.x} width={cell.width} height={height} fill={INK[900]} opacity={0.05} />
                ) : null,
              )}
              <g className="draw-x">
                {lines.map((line) => (
                  <ProfileLine key={line.id} line={line} cells={cells} scale={line.axis === 'left' ? left : right} />
                ))}
              </g>
              <BlockCapsule cells={cells} width={width} y={height + CAPSULE_TOP} scores={scores} median={scoreMedian} highlighted={highlighted} />
              <PositionLabels cells={cells} labels={positionLabels} height={height} highlighted={highlighted} />
            </>
          )
        }}
      </ColumnPlot>
      {state.hover ? (
        <HoverCard hover={state.hover}>
          <p className="mb-1 font-semibold text-slate-900">{positionLabels[state.hover.index]}</p>
          {lines.map((line) => (
            <TooltipRow key={line.id} label={line.label} value={fmt(line.values[state.hover?.index ?? 0], line.digits)} color={line.color} />
          ))}
        </HoverCard>
      ) : null}
    </div>
  )
}
