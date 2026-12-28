// Links between views. A plain hash link to another view would change the page under the reader
// without the cross-fade of the tabs and without returning to the top. One listener on the
// document sends those clicks through the same path as a tab.

import { useEffect } from 'react'
import { parseHash } from '../lib/route'
import { goToView } from './transition'

const VIEW_LINK = 'a[href^="#/"]'

function opensElsewhere(event: MouseEvent, link: HTMLAnchorElement): boolean {
  return event.button !== 0 || event.metaKey || event.ctrlKey || event.shiftKey || event.altKey || link.target === '_blank'
}

function onDocumentClick(event: MouseEvent): void {
  if (event.defaultPrevented || !(event.target instanceof Element)) return
  const link = event.target.closest<HTMLAnchorElement>(VIEW_LINK)
  if (!link || opensElsewhere(event, link)) return
  const next = parseHash(link.getAttribute('href') ?? '')
  // A link inside the current view only changes its state, which the browser handles.
  if (next.view === parseHash(window.location.hash).view) return
  event.preventDefault()
  // A click with detail 0 came from the keyboard, where the change is applied at once.
  goToView(next.view, { params: next.params, instant: event.detail === 0 })
}

/** Routes clicks on links to another view through the view change of the tabs. */
export function useViewLinks(): void {
  useEffect(() => {
    document.addEventListener('click', onDocumentClick)
    return () => document.removeEventListener('click', onDocumentClick)
  }, [])
}
