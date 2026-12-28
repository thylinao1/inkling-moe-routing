import type { ReactNode } from 'react'
import { cssVars } from '../../lib/motion'

/** The panel starts to slide in before the first block rises. */
const PANEL_BEAT_MS = 120
/** The step of the shared rise-in class, repeated here to time the marks inside a block. */
const BLOCK_STEP_MS = 45
/** Meters, lines and cells start once their block is on its way in. */
const MARK_LAG_MS = 100
/** A line in this narrow panel is drawn faster than one across a full page. */
const DRAW_MS = 720
const LAST_STAGGERED = 4

/**
 * One block of the panel, arriving from the top in order. It sets the delays that the shared
 * mark classes read, and exposes --parity-beat for rows that add their own stagger to it.
 */
export function Arrive({ order, children }: { order: number; children: ReactNode }) {
  const index = Math.min(order, LAST_STAGGERED)
  const beat = `${PANEL_BEAT_MS + index * BLOCK_STEP_MS + MARK_LAG_MS}ms`
  return (
    <div
      className="parity-arrive rise-in"
      style={cssVars({
        '--i': index,
        '--rise-delay': `${PANEL_BEAT_MS}ms`,
        '--parity-beat': beat,
        '--grow-delay': beat,
        '--draw-delay': beat,
        '--dur-draw': `${DRAW_MS}ms`,
      })}
    >
      {children}
    </div>
  )
}
