import { INK, scoreColor } from '../../../lib/colors'
import { cssVars } from '../../../lib/motion'

const CAPSULE_FILL = 'rgba(226, 232, 240, 0.7)'
const CAPSULE_PAD = 4
const CELL_GAP = 2
export const CAPSULE_HEIGHT = 30
/** Stagger units (9ms each) between two cells: the capsule fills while the lines above it are drawn. */
const CELL_STAGGER = 6

/** One cell per block position, laid out like a capsule of the visit rail at size lg. */
export interface BlockCell {
  position: number
  x: number
  width: number
  cx: number
}

export function blockCells(width: number, count: number): BlockCell[] {
  const cell = Math.max(0, (width - 2 * CAPSULE_PAD - (count - 1) * CELL_GAP) / count)
  return Array.from({ length: count }, (_, position) => {
    const x = CAPSULE_PAD + position * (cell + CELL_GAP)
    return { position, x, width: cell, cx: x + cell / 2 }
  })
}

interface BlockCapsuleProps {
  cells: readonly BlockCell[]
  width: number
  /** Top of the capsule inside the plot. */
  y: number
  /** Explanation score per position, for the tint. */
  scores: readonly (number | null)[]
  median: number
  highlighted: number | null
}

/** The six block positions as one capsule, tinted by explanation score like the visit rail. */
export function BlockCapsule({ cells, width, y, scores, median, highlighted }: BlockCapsuleProps) {
  return (
    <g transform={`translate(0, ${y})`}>
      <rect width={width} height={CAPSULE_HEIGHT} rx={7} fill={CAPSULE_FILL} />
      {cells.map((cell) => {
        const score = scores[cell.position]
        const active = cell.position === highlighted
        return (
          <g key={cell.position} className="cell-in" style={{ ...cssVars({ '--i': cell.position * CELL_STAGGER }), transformBox: 'fill-box', transformOrigin: 'center' }}>
            <rect
              x={cell.x}
              y={CAPSULE_PAD}
              width={cell.width}
              height={CAPSULE_HEIGHT - 2 * CAPSULE_PAD}
              rx={4}
              fill={score === null || score === undefined ? '#ffffff' : scoreColor(score, median)}
              stroke={active ? INK[900] : 'none'}
              strokeWidth={2}
            />
            <text
              x={cell.cx}
              y={CAPSULE_HEIGHT / 2}
              dy="0.35em"
              textAnchor="middle"
              fontSize={10}
              fontWeight={active ? 600 : 500}
              fill={active ? INK[900] : INK[700]}
            >
              {cell.position}
            </text>
          </g>
        )
      })}
    </g>
  )
}
