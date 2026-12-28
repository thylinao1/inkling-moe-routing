// Motion helpers shared by the shell, the kit and the charts.
// The rules they encode: content enters once, when it first scrolls into view; nothing is animated
// for a reader who asked for reduced motion; a change made from the keyboard is applied at once.

import { useCallback, useEffect, useLayoutEffect, useRef, useState, useSyncExternalStore, type CSSProperties } from 'react'

/* ------------------------------------------------------------------------------------------ */
/* Pure helpers (covered by motion.test.ts)                                                    */
/* ------------------------------------------------------------------------------------------ */

/** Delay in ms of the item at `index` in a staggered group, capped so long lists do not drag. */
export function staggerDelay(index: number, step = 55, cap = 330): number {
  if (!Number.isFinite(index) || index <= 0) return 0
  return Math.min(cap, Math.round(index * step))
}

/**
 * Index of the section a reader is in: the last one whose top edge has passed `line` (px from the
 * top of the viewport). Before the first section it is 0. At the very end of a scrolled page it is
 * the last section, which may be too short to ever reach the line.
 */
export function pickActiveSection(tops: readonly number[], line: number, atEnd = false): number {
  if (tops.length === 0) return -1
  if (atEnd) return tops.length - 1
  let active = 0
  for (let index = 0; index < tops.length; index += 1) {
    if (tops[index] <= line) active = index
  }
  return active
}

export interface Box {
  left: number
  top: number
  right: number
  bottom: number
}

/** Box of `inner` as insets from the edges of `outer`, both given as client rects. */
export function insetWithin(outer: Pick<DOMRect, 'left' | 'top' | 'right' | 'bottom'>, inner: Pick<DOMRect, 'left' | 'top' | 'right' | 'bottom'>): Box {
  return {
    left: Math.max(0, inner.left - outer.left),
    top: Math.max(0, inner.top - outer.top),
    right: Math.max(0, outer.right - inner.right),
    bottom: Math.max(0, outer.bottom - inner.bottom),
  }
}

/** clip-path that shows only `box`. Without a box everything is clipped away. */
export function clipFor(box: Box | null, radius: number | string = 999): string {
  if (!box) return 'inset(50%)'
  const round = typeof radius === 'number' ? `${radius}px` : radius
  const px = (value: number): string => `${Math.round(value * 100) / 100}px`
  return `inset(${px(box.top)} ${px(box.right)} ${px(box.bottom)} ${px(box.left)} round ${round})`
}

/** Custom properties for a style prop, such as the stagger index read by the stylesheet. */
export function cssVars(vars: Record<`--${string}`, string | number>): CSSProperties {
  return vars as CSSProperties
}

/* ------------------------------------------------------------------------------------------ */
/* Reduced motion                                                                              */
/* ------------------------------------------------------------------------------------------ */

const REDUCED_QUERY = '(prefers-reduced-motion: reduce)'

function canMatchMedia(): boolean {
  return typeof window !== 'undefined' && typeof window.matchMedia === 'function'
}

export function prefersReducedMotion(): boolean {
  return canMatchMedia() && window.matchMedia(REDUCED_QUERY).matches
}

function subscribeReduced(listener: () => void): () => void {
  if (!canMatchMedia()) return () => {}
  const query = window.matchMedia(REDUCED_QUERY)
  query.addEventListener('change', listener)
  return () => query.removeEventListener('change', listener)
}

export function usePrefersReducedMotion(): boolean {
  return useSyncExternalStore(subscribeReduced, prefersReducedMotion, () => false)
}

/* ------------------------------------------------------------------------------------------ */
/* Keyboard or pointer                                                                         */
/* ------------------------------------------------------------------------------------------ */

let keyboardLast = false

/**
 * Records the kind of the last input, also as `data-input` on the root element. The stylesheet
 * reads it to switch off movement after a key press, so no component has to pass a flag down.
 */
function setInputMode(mode: 'keyboard' | 'pointer'): void {
  keyboardLast = mode === 'keyboard'
  const root = document.documentElement
  if (root.dataset.input !== mode) root.dataset.input = mode
}

if (typeof window !== 'undefined') {
  window.addEventListener(
    'keydown',
    (event) => {
      if (!event.metaKey && !event.ctrlKey && !event.altKey) setInputMode('keyboard')
    },
    true,
  )
  const pointer = (): void => setInputMode('pointer')
  window.addEventListener('pointerdown', pointer, true)
  window.addEventListener('pointermove', pointer, { capture: true, passive: true })
}

/**
 * True when the last thing the reader did was press a key. A selection that moves under the
 * arrow keys is applied at once: an animation there is seen hundreds of times and only adds delay.
 */
export function lastInputWasKeyboard(): boolean {
  return keyboardLast
}

/* ------------------------------------------------------------------------------------------ */
/* In view, once                                                                               */
/* ------------------------------------------------------------------------------------------ */

type Seen = () => void

/** How far above the viewport a region still counts as seen. More than any page is tall. */
const PASSED_REACH_PX = 200_000

const pending = new WeakMap<Element, Seen>()
let sharedObserver: IntersectionObserver | null = null

/** One observer serves every reveal on the page. */
function observer(): IntersectionObserver | null {
  if (typeof IntersectionObserver === 'undefined') return null
  sharedObserver ??= new IntersectionObserver(
    (entries) => {
      for (const entry of entries) {
        if (!entry.isIntersecting) continue
        const seen = pending.get(entry.target)
        pending.delete(entry.target)
        sharedObserver?.unobserve(entry.target)
        seen?.()
      }
    },
    // The bottom margin holds a reveal back until the element is a little way into the viewport.
    // The top margin reaches far above it, so a region the reader has jumped past also counts as
    // seen: an observer only reports a change, and a region that goes from below the viewport to
    // above it in one jump would otherwise never change. Coming back up then shows its content.
    { rootMargin: `${PASSED_REACH_PX}px 0px -7% 0px`, threshold: 0 },
  )
  return sharedObserver
}

/**
 * Reports whether the element has entered the viewport, and stays true from then on.
 * It is true straight away under reduced motion and where the browser cannot observe, so a
 * reveal can never leave content hidden.
 *
 *   const [ref, seen] = useInView<HTMLDivElement>()
 *   return <div ref={ref} data-reveal={seen ? 'shown' : 'pending'}>...</div>
 */
export function useInView<T extends Element>(): [(node: T | null) => void, boolean] {
  const reduced = usePrefersReducedMotion()
  const [seen, setSeen] = useState(false)
  const current = useRef<T | null>(null)

  const ref = useCallback((node: T | null) => {
    if (current.current) {
      pending.delete(current.current)
      sharedObserver?.unobserve(current.current)
    }
    current.current = node
    if (!node) return
    const shared = observer()
    if (!shared) {
      setSeen(true)
      return
    }
    pending.set(node, () => setSeen(true))
    shared.observe(node)
  }, [])

  return [ref, seen || reduced]
}

/** The reveal state as the attribute value the stylesheet reads. */
export function revealState(seen: boolean): 'shown' | 'pending' {
  return seen ? 'shown' : 'pending'
}

/* ------------------------------------------------------------------------------------------ */
/* Sliding selection                                                                           */
/* ------------------------------------------------------------------------------------------ */

interface ActiveBox<T extends HTMLElement> {
  /** Attach to the element that holds the items. */
  ref: (node: T | null) => void
  /** Insets of the chosen item inside that element, or null before the first measurement. */
  box: Box | null
  /** False until the first box has been painted, so the fill does not slide in from nowhere. */
  settled: boolean
}

function sameBox(a: Box | null, b: Box): boolean {
  return a !== null && a.left === b.left && a.top === b.top && a.right === b.right && a.bottom === b.bottom
}

/**
 * Measures the item matching `selector` inside a container, for a selection that slides between
 * items. It measures again when the container, an item or the fonts change size.
 */
export function useActiveBox<T extends HTMLElement>(selector: string, deps: readonly unknown[]): ActiveBox<T> {
  // The container is kept in state, not in a ref object: a list that mounts later than the
  // component (the section list waits for its sections) still gets measured and observed.
  const [container, setContainer] = useState<T | null>(null)
  const [box, setBox] = useState<Box | null>(null)
  const [settled, setSettled] = useState(false)

  const measure = useCallback(() => {
    const active = container?.querySelector<HTMLElement>(selector)
    if (!container || !active) {
      setBox(null)
      return
    }
    const next = insetWithin(container.getBoundingClientRect(), active.getBoundingClientRect())
    setBox((previous) => (sameBox(previous, next) ? previous : next))
  }, [container, selector])

  // eslint-disable-next-line react-hooks/exhaustive-deps
  useLayoutEffect(measure, [measure, ...deps])

  useEffect(() => {
    if (!container || typeof ResizeObserver === 'undefined') return
    const resize = new ResizeObserver(measure)
    resize.observe(container)
    for (const child of Array.from(container.children)) resize.observe(child)
    let live = true
    void document.fonts?.ready.then(() => {
      if (live) measure()
    })
    // Two frames: one to paint the first box, one more before movement is allowed.
    let frame = requestAnimationFrame(() => {
      frame = requestAnimationFrame(() => setSettled(true))
    })
    return () => {
      live = false
      resize.disconnect()
      cancelAnimationFrame(frame)
    }
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [container, measure, ...deps])

  return { ref: setContainer, box, settled }
}
