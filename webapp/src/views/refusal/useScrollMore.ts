import { useCallback, useEffect, useLayoutEffect, useState, type RefObject } from 'react'

/** Height of the fade at the lower edge of a scroll area, the same value as in FADE_CLASS. */
export const FADE_PX = 24

/** Fades the lower edge of a scroll area. A header stuck to its top stays fully visible. */
export const FADE_CLASS = '[mask-image:linear-gradient(to_bottom,black_calc(100%-24px),transparent)]'

/** Distance from the end within which the end counts as reached. */
const END_SLACK_PX = 4

/** True while more content remains below the visible part of the scroll area. */
export function useScrollMore(ref: RefObject<HTMLElement | null>): boolean {
  const [more, setMore] = useState(false)

  const measure = useCallback(() => {
    const area = ref.current
    if (area) setMore(area.scrollTop + area.clientHeight < area.scrollHeight - END_SLACK_PX)
  }, [ref])

  // After every render, since a filter or another list changes the height of the content.
  useLayoutEffect(measure)

  useEffect(() => {
    const area = ref.current
    if (!area) return
    area.addEventListener('scroll', measure, { passive: true })
    const resize = typeof ResizeObserver === 'undefined' ? null : new ResizeObserver(measure)
    resize?.observe(area)
    return () => {
      area.removeEventListener('scroll', measure)
      resize?.disconnect()
    }
  }, [ref, measure])

  return more
}
