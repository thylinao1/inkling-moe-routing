import { useCallback, useEffect, useId, useLayoutEffect, useRef, useState, type ReactNode } from 'react'
import { createPortal } from 'react-dom'
import { lastInputWasKeyboard } from '../lib/motion'
import { cx } from './cx'

interface TooltipProps {
  /** Tooltip body. Keep it short. */
  content: ReactNode
  children: ReactNode
  className?: string
  /** Render the trigger wrapper as a block-level element. */
  block?: boolean
  /** Allow clicking/tapping the trigger to toggle the tooltip immediately (for ? and glossary terms). */
  clickable?: boolean
}

interface Position {
  left: number
  top: number
  /** Side of the trigger the tooltip sits on, which is also where it grows from. */
  side: 'above' | 'below'
}

const VIEWPORT_MARGIN = 8
const GAP = 6
/** Wait before the first tooltip, so a pointer that only crosses a trigger opens nothing. */
const OPEN_DELAY_MS = 320
/** After one tooltip has been read, its neighbours open at once for this long. */
const WARM_MS = 420

let warmUntil = 0

/**
 * Hover and focus tooltip in the Neuronpedia style: white, slate hairline, 11px text.
 * Rendered in a portal with fixed positioning so it is never clipped by a scrolling pane.
 * The first one waits a moment and fades in from its trigger. While the reader moves along a row
 * of triggers, the next ones appear at once.
 */
export function Tooltip({ content, children, className, block = false, clickable = false }: TooltipProps) {
  const id = useId()
  const triggerRef = useRef<HTMLSpanElement>(null)
  const tipRef = useRef<HTMLDivElement>(null)
  const timer = useRef<number | null>(null)
  const [open, setOpen] = useState(false)
  const [instant, setInstant] = useState(false)
  const [position, setPosition] = useState<Position | null>(null)

  const cancel = useCallback(() => {
    if (timer.current !== null) window.clearTimeout(timer.current)
    timer.current = null
  }, [])

  const show = useCallback(
    (immediately: boolean) => {
      cancel()
      const warm = performance.now() < warmUntil
      if (immediately || warm) {
        setInstant(true)
        setOpen(true)
        return
      }
      timer.current = window.setTimeout(() => {
        setInstant(false)
        setOpen(true)
      }, OPEN_DELAY_MS)
    },
    [cancel],
  )

  const hide = useCallback(() => {
    cancel()
    setOpen((wasOpen) => {
      if (wasOpen) warmUntil = performance.now() + WARM_MS
      return false
    })
    setPosition(null)
  }, [cancel])

  useEffect(() => cancel, [cancel])

  useEffect(() => {
    if (!open) return
    const onKeyDown = (event: KeyboardEvent) => {
      if (event.key === 'Escape') hide()
    }
    const onPointerDown = (event: PointerEvent) => {
      if (!clickable) return
      const target = event.target as Node | null
      if (target && !triggerRef.current?.contains(target) && !tipRef.current?.contains(target)) hide()
    }
    window.addEventListener('keydown', onKeyDown)
    window.addEventListener('pointerdown', onPointerDown)
    return () => {
      window.removeEventListener('keydown', onKeyDown)
      window.removeEventListener('pointerdown', onPointerDown)
    }
  }, [open, hide, clickable])

  useLayoutEffect(() => {
    if (!open || !triggerRef.current || !tipRef.current) return
    const trigger = triggerRef.current.getBoundingClientRect()
    const tip = tipRef.current
    const width = tip.offsetWidth
    const height = tip.offsetHeight
    const centered = trigger.left + trigger.width / 2 - width / 2
    const left = Math.min(Math.max(centered, VIEWPORT_MARGIN), window.innerWidth - width - VIEWPORT_MARGIN)
    const above = trigger.top - height - GAP
    const fits = above >= VIEWPORT_MARGIN
    setPosition({ left, top: fits ? above : trigger.bottom + GAP, side: fits ? 'above' : 'below' })
  }, [open, content])

  const Wrapper = block ? 'div' : 'span'
  return (
    <>
      <Wrapper
        ref={triggerRef as never}
        aria-describedby={open ? id : undefined}
        data-tip=""
        onMouseEnter={() => show(false)}
        onMouseLeave={hide}
        onFocus={() => show(lastInputWasKeyboard())}
        onBlur={hide}
        onClick={clickable ? () => (open ? hide() : show(true)) : undefined}
        className={cx(block ? 'block' : 'inline-flex', className)}
      >
        {children}
      </Wrapper>
      {open
        ? createPortal(
            <div
              ref={tipRef}
              id={id}
              role="tooltip"
              data-instant={instant}
              style={{
                left: position?.left ?? 0,
                top: position?.top ?? 0,
                visibility: position ? 'visible' : 'hidden',
                transformOrigin: position?.side === 'below' ? 'center top' : 'center bottom',
              }}
              className="tip pointer-events-none fixed z-50 max-w-72 rounded-md border border-slate-200 bg-white px-2.5 py-1.5 text-mini leading-snug text-slate-600 shadow-lift"
            >
              {content}
            </div>,
            document.body,
          )
        : null}
    </>
  )
}
