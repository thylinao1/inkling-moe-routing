import type { ReactNode } from 'react'
import { clipFor, type Box } from '../lib/motion'
import { cx } from './cx'

interface SlidingFillProps {
  /** Box of the selected item inside the group, from useActiveBox. */
  box: Box | null
  /** Move at once: before the first paint, and for a change made from the keyboard. */
  instant: boolean
  /** Corner radius of the selection in px. */
  radius: number
  /**
   * The layout classes of the group, repeated here, and the look of the selected state. The copies
   * inside must take exactly the room of the originals, or the labels will not line up.
   */
  className: string
  /** One copy of every label, in the look of the selected state. */
  children: ReactNode
  /** Give the selection a low shadow, for a thumb that sits above its track. */
  lifted?: boolean
}

/**
 * The selected state of a group, drawn once over the whole group and clipped to the selected
 * item. Changing the selection moves the clip. Fill and label colour therefore change together,
 * along one edge, which separate colour transitions on each item cannot do.
 */
export function SlidingFill({ box, instant, radius, className, children, lifted = false }: SlidingFillProps) {
  return (
    <div aria-hidden className={cx('pointer-events-none absolute inset-0 select-none', lifted && 'drop-shadow-[0_1px_1px_rgb(15_23_42/0.16)]')}>
      <div data-instant={instant} className={cx('slide-fill absolute inset-0', className)} style={{ clipPath: clipFor(box, radius) }}>
        {children}
      </div>
    </div>
  )
}
