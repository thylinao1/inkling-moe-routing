import { useEffect, useState } from 'react'
import { useInView } from '../../lib/motion'

/** Longer than the longest first-view entrance in this view. */
const ENTRANCE_MS = 1300

/**
 * Follows the one entrance of a pane. `done` turns true once the pane has been seen and its
 * entrance has had time to run, so that later changes of selection do not play it again.
 */
export function useEntrance<T extends Element>(): [(node: T | null) => void, boolean] {
  const [ref, seen] = useInView<T>()
  const [done, setDone] = useState(false)
  useEffect(() => {
    if (!seen) return
    const timer = window.setTimeout(() => setDone(true), ENTRANCE_MS)
    return () => window.clearTimeout(timer)
  }, [seen])
  return [ref, done]
}
