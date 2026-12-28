import { useState } from 'react'
import { INK } from '../../lib/colors'
import { cssVars, lastInputWasKeyboard } from '../../lib/motion'
import type { KeptLink } from './columns'
import { ROW_HEIGHT } from './ExpertRow'

/** Matches the gutter columns of the grid in LoopColumns. */
const GUTTER_WIDTH = 56
/** Distance of the end dots from the panes on either side. */
const PORT_INSET = 4
const PORT_RADIUS = 2
const FADED = 0.25
const DRAW_MS = 480

interface LinkLinesProps {
  links: readonly KeptLink[]
  highlighted: number | null
}

function LinkLines({ links, highlighted }: LinkLinesProps) {
  const middle = GUTTER_WIDTH / 2
  const end = GUTTER_WIDTH - PORT_INSET
  const rowCentre = (row: number): number => (row + 0.5) * ROW_HEIGHT
  // The highlighted curve is drawn last so that it lies on top of the others.
  const ordered = [...links.filter((link) => link.expert !== highlighted), ...links.filter((link) => link.expert === highlighted)]
  return ordered.map((link) => {
    const active = link.expert === highlighted
    const from = rowCentre(link.from)
    const to = rowCentre(link.to)
    const color = active ? INK[900] : INK[300]
    return (
      <g key={link.expert} opacity={highlighted === null || active ? 1 : FADED} className="transition-opacity duration-150">
        <path
          d={`M ${PORT_INSET} ${from} C ${middle} ${from} ${middle} ${to} ${end} ${to}`}
          fill="none"
          stroke={color}
          strokeWidth={1.25}
          className="transition-[stroke] duration-150"
        />
        <circle cx={PORT_INSET} cy={from} r={PORT_RADIUS} fill={color} className="transition-[fill] duration-150" />
        <circle cx={end} cy={to} r={PORT_RADIUS} fill={color} className="transition-[fill] duration-150" />
      </g>
    )
  })
}

interface LinkGutterProps extends LinkLinesProps {
  /** Token and layer the links belong to. */
  id: string
  rows: number
  /** Distance from the top of the panes to their first row. */
  top: number
  /** Delay of the first drawing in ms. */
  delay: number
  settled: boolean
}

interface Shown {
  id: string
  links: readonly KeptLink[]
  /** Links of the selection before, while they fade out. */
  previous: readonly KeptLink[] | null
}

/**
 * Curves that join the row of each kept expert on one pass to its row on the next pass. They are
 * drawn from left to right on first view. A new selection cross-fades them.
 */
export function LinkGutter({ id, links, rows, highlighted, top, delay, settled }: LinkGutterProps) {
  const [shown, setShown] = useState<Shown>({ id, links, previous: null })
  if (shown.id !== id) setShown({ id, links, previous: lastInputWasKeyboard() ? null : shown.links })
  const previous = settled ? shown.previous : null
  const entrance = settled ? (previous ? 'fade-in' : undefined) : 'draw-x'
  return (
    <div aria-hidden className="hidden lg:block" style={{ paddingTop: top }}>
      <svg width={GUTTER_WIDTH} height={rows * ROW_HEIGHT} className="block">
        {previous ? (
          <g key={`before ${id}`} className="tok-links-out">
            <LinkLines links={previous} highlighted={null} />
          </g>
        ) : null}
        <g key={id} className={entrance} style={cssVars({ '--dur-draw': `${DRAW_MS}ms`, '--draw-delay': `${delay}ms` })}>
          <LinkLines links={links} highlighted={highlighted} />
        </g>
      </svg>
    </div>
  )
}
