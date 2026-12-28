import { useCallback, useRef, useState } from 'react'

/**
 * Tracks the content width of an element. Returns a ref callback and the width in px
 * (0 until the element has been measured).
 *
 *   const [ref, width] = useMeasure<HTMLDivElement>()
 *   return <div ref={ref}>{width > 0 ? <svg width={width} /> : null}</div>
 */
export function useMeasure<T extends Element>(): [(node: T | null) => void, number] {
  const [width, setWidth] = useState(0)
  const observer = useRef<ResizeObserver | null>(null)

  const ref = useCallback((node: T | null) => {
    observer.current?.disconnect()
    observer.current = null
    if (!node) return
    setWidth(Math.floor(node.getBoundingClientRect().width))
    const next = new ResizeObserver((entries) => {
      const entry = entries[0]
      if (!entry) return
      const measured = Math.floor(entry.contentRect.width)
      setWidth((current) => (current === measured ? current : measured))
    })
    next.observe(node)
    observer.current = next
  }, [])

  return [ref, width]
}
