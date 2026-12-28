import { useState, type ReactNode } from 'react'
import { lastInputWasKeyboard } from '../../../lib/motion'
import { cx } from '../../../ui'

/**
 * A block of text that is replaced when the selection changes. Give it a key made of what changed:
 * the new block then fades up in place. A change made from the keyboard is applied at once.
 */
export function SwapBlock({ children, className }: { children: ReactNode; className?: string }) {
  // Read once, so that a later render cannot start the animation again.
  const [moves] = useState(() => !lastInputWasKeyboard())
  return <div className={cx(moves && 'refusal-swap', className)}>{children}</div>
}
