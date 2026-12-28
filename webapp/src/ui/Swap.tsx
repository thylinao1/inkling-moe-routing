import { useState, type ReactNode } from 'react'
import { lastInputWasKeyboard } from '../lib/motion'
import { cx } from './cx'

interface SwapProps {
  /** Changes whenever the value changes. The new value is then swapped in. */
  id: string | number
  children: ReactNode
  className?: string
  /** A div holds block content such as a list or a paragraph. */
  as?: 'span' | 'div'
}

/**
 * A value that is replaced in place when the selection changes. The new value rises in over a
 * short blur. The value shown is always the final one: nothing is counted up through numbers
 * that are not in the data.
 *
 * The first value arrives at rest, since its container has an entrance of its own, and a change
 * made from the keyboard is applied at once.
 */
export function Swap({ id, children, className, as: Tag = 'span' }: SwapProps) {
  const [shown, setShown] = useState({ id, animate: false })
  if (shown.id !== id) setShown({ id, animate: !lastInputWasKeyboard() })
  return (
    <Tag key={id} className={cx(Tag === 'span' && 'inline-block', shown.animate && 'swap-in', className)}>
      {children}
    </Tag>
  )
}
