// Changing view. Where the browser supports view transitions the old page cross-fades into the
// new one. The code and data of the new view are fetched first, within a short budget, so the
// page that fades in is the view itself and not its loading state.

import { flushSync } from 'react-dom'
import { loadBundle } from '../data/bundles'
import { prefersReducedMotion } from '../lib/motion'
import type { ParamPatch, ViewId } from '../lib/route'
import { navigate } from './router'
import { VIEWS } from './views'

/** Longest a click waits for the next view to be ready before the change starts anyway. */
const PRELOAD_BUDGET_MS = 260

interface GoOptions {
  params?: ParamPatch
  /** Skip the cross-fade, for a change made from the keyboard. */
  instant?: boolean
}

function wait(ms: number): Promise<void> {
  return new Promise((done) => window.setTimeout(done, ms))
}

/** Starts fetching what a view needs. Safe to call on hover: every request is shared. */
export function preloadView(view: ViewId): Promise<void> {
  const entry = VIEWS.find((candidate) => candidate.id === view)
  if (!entry) return Promise.resolve()
  return Promise.all([entry.load(), ...entry.bundles.map((key) => loadBundle(key))]).then(
    () => undefined,
    // A failed fetch is reported by the view itself once it is open.
    () => undefined,
  )
}

/** Counts requests, so that a view asked for earlier cannot open after a later one. */
let lastRequest = 0

/** Opens a view, cross-fading from the current one when that is possible. */
export function goToView(view: ViewId, { params, instant = false }: GoOptions = {}): void {
  const request = ++lastRequest
  const open = (): void => navigate(view, params)
  if (instant || prefersReducedMotion() || typeof document.startViewTransition !== 'function') {
    open()
    return
  }
  void Promise.race([preloadView(view), wait(PRELOAD_BUDGET_MS)]).then(() => {
    if (request !== lastRequest) return
    document.startViewTransition(() => flushSync(open))
  })
}
