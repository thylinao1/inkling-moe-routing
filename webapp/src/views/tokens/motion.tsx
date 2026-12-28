// Motion state of the token routing view: values swapped in place, and entrances that play once.

import { useState, type ReactNode } from 'react'
import { lastInputWasKeyboard } from '../../lib/motion'
import { cx } from '../../ui'

interface SwappedProps {
  /** Changes whenever the selection behind the content changes. */
  id: string | number
  children: ReactNode
  as?: 'span' | 'div'
  /** Layout of the element. A span without one is an inline block. */
  className?: string
}

/**
 * Content replaced in place by a new selection. Unlike Swap it does not animate on first mount,
 * applies a change made from the keyboard at once, and can hold block content.
 */
export function Swapped({ id, children, as: Tag = 'span', className }: SwappedProps) {
  const [shown, setShown] = useState({ id, animate: false })
  if (shown.id !== id) setShown({ id, animate: !lastInputWasKeyboard() })
  return (
    <Tag key={id} className={cx(className ?? (Tag === 'span' ? 'inline-block' : undefined), shown.animate && 'tok-swap')}>
      {children}
    </Tag>
  )
}

/**
 * False until the selection first changes after its content has been seen. Entrances belong to
 * the first view only, so a settled region (data-settled) switches them off.
 */
export function useSettled(id: string | number, seen: boolean): boolean {
  const [baseline, setBaseline] = useState(id)
  const [settled, setSettled] = useState(false)
  if (!settled && id !== baseline) {
    if (seen) setSettled(true)
    else setBaseline(id)
  }
  return settled
}
