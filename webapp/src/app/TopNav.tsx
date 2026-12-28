import { ArrowUpRight, ShieldCheck } from 'lucide-react'
import type { MouseEvent } from 'react'
import { neuronpediaModelUrl } from '../lib/experts'
import { lastInputWasKeyboard, useActiveBox } from '../lib/motion'
import type { ViewId } from '../lib/route'
import { SlidingFill } from '../ui'
import { hrefFor } from './router'
import { goToView, preloadView } from './transition'
import { VIEWS } from './views'

function Wordmark() {
  return (
    <a
      href={hrefFor('overview')}
      onClick={(event) => {
        if (event.metaKey || event.ctrlKey || event.shiftKey || event.altKey || event.button !== 0) return
        event.preventDefault()
        goToView('overview', { instant: event.detail === 0 })
      }}
      className="tx flex shrink-0 items-center gap-2 rounded-md"
      aria-label="Inkling 2 Mini MoE Routing Explorer, overview"
    >
      <svg aria-hidden viewBox="0 0 32 32" className="size-6">
        <rect width="32" height="32" rx="7" fill="#0369a1" />
        <g fill="#ffffff">
          <rect x="6" y="7" width="5" height="5" rx="1.2" opacity=".55" />
          <rect x="13.5" y="7" width="5" height="5" rx="1.2" />
          <rect x="21" y="7" width="5" height="5" rx="1.2" opacity=".55" />
          <rect x="6" y="13.5" width="5" height="5" rx="1.2" />
          <rect x="13.5" y="13.5" width="5" height="5" rx="1.2" opacity=".55" />
          <rect x="21" y="13.5" width="5" height="5" rx="1.2" />
          <rect x="6" y="20" width="5" height="5" rx="1.2" opacity=".55" />
          <rect x="13.5" y="20" width="5" height="5" rx="1.2" opacity=".55" />
          <rect x="21" y="20" width="5" height="5" rx="1.2" />
        </g>
      </svg>
      <span className="flex items-baseline gap-1.5 whitespace-nowrap">
        <span className="text-base font-semibold tracking-[-0.015em] text-slate-900">Inkling 2 Mini</span>
        <span className="hidden text-[13px] text-slate-500 lg:inline">MoE Routing Explorer</span>
      </span>
    </a>
  )
}

/** Shared by the list of views and by its copy in the selection layer, so the two line up. */
const VIEW_LIST = 'flex items-center gap-1'
const VIEW_ITEM = 'block rounded-full px-2.5 py-1 text-[13px] whitespace-nowrap lg:px-3'

interface TopNavProps {
  view: ViewId
  panelOpen: boolean
  onOpenPanel: () => void
}

/**
 * The fixed 48px bar, in the proportions of the one on neuronpedia.org: wordmark, the four views
 * as pills, and two pills at the right. The fill of the open view slides to the next one.
 */
export function TopNav({ view, panelOpen, onOpenPanel }: TopNavProps) {
  const { ref, box, settled } = useActiveBox<HTMLUListElement>('[aria-current="page"]', [view])

  const open = (event: MouseEvent<HTMLAnchorElement>, id: ViewId): void => {
    // Let the browser handle modified clicks (new tab, new window).
    if (event.metaKey || event.ctrlKey || event.shiftKey || event.altKey || event.button !== 0) return
    event.preventDefault()
    // detail is 0 when the link was activated from the keyboard.
    goToView(id, { instant: event.detail === 0 })
  }

  return (
    <div className="flex h-12 items-center gap-3 border-b border-slate-200 bg-white px-4 lg:gap-5 lg:px-5">
      <Wordmark />
      <nav aria-label="Views" className="scroll-quiet min-w-0 flex-1 overflow-x-auto">
        <div className="relative isolate inline-block align-middle">
          <ul ref={ref} className={VIEW_LIST}>
            {VIEWS.map((entry) => (
              <li key={entry.id}>
                <a
                  href={hrefFor(entry.id)}
                  aria-current={entry.id === view ? 'page' : undefined}
                  aria-label={entry.label}
                  title={entry.label}
                  data-view={entry.id}
                  onClick={(event) => open(event, entry.id)}
                  onMouseEnter={() => void preloadView(entry.id)}
                  onFocus={() => void preloadView(entry.id)}
                  className={`tx press ${VIEW_ITEM} text-slate-500 hover:bg-sky-100 hover:text-sky-700`}
                >
                  {entry.short}
                </a>
              </li>
            ))}
          </ul>
          <SlidingFill box={box} instant={!settled || lastInputWasKeyboard()} radius={999} className={`${VIEW_LIST} bg-sky-700`}>
            {VIEWS.map((entry) => (
              <span key={entry.id} className={`${VIEW_ITEM} text-white`}>
                {entry.short}
              </span>
            ))}
          </SlidingFill>
        </div>
      </nav>
      <div className="flex shrink-0 items-center gap-2">
        <button
          type="button"
          onClick={onOpenPanel}
          aria-expanded={panelOpen}
          aria-haspopup="dialog"
          className="tx press inline-flex items-center gap-1.5 rounded-full bg-slate-100 px-3 py-1 text-[13px] font-medium whitespace-nowrap text-slate-600 hover:bg-slate-200 hover:text-slate-900"
        >
          <ShieldCheck aria-hidden className="size-3.5 text-emerald-600" />
          Parity &amp; Caveats
        </button>
        <a
          href={neuronpediaModelUrl()}
          target="_blank"
          rel="noopener noreferrer"
          className="tx press hidden items-center gap-0.5 rounded-full bg-sky-100 px-3 py-1 text-[13px] font-medium whitespace-nowrap text-sky-700 hover:bg-sky-200 md:inline-flex"
        >
          Neuronpedia
          <ArrowUpRight aria-hidden className="size-3.5 opacity-70" />
          <span className="sr-only"> (opens in a new tab)</span>
        </a>
      </div>
    </div>
  )
}
