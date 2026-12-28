import { X } from 'lucide-react'
import { useEffect, useId, useRef, useState, type ReactNode } from 'react'
import { createPortal } from 'react-dom'

interface DrawerProps {
  open: boolean
  onClose: () => void
  title: string
  subtitle?: string
  children: ReactNode
  /** Width in px on wide screens. */
  width?: number
}

const FOCUSABLE = 'a[href], button:not([disabled]), input, select, textarea, [tabindex]:not([tabindex="-1"])'
/** Longest the panel may take to leave before it is removed, if no transition end arrives. */
const LEAVE_MS = 280

type Stage = 'closed' | 'open' | 'closing'

/**
 * Slide-over panel from the right. Closes on Escape or a click on the backdrop.
 * It slides in on the drawer curve and leaves faster than it arrived. Both are transitions, so
 * opening it again while it is leaving turns it around from where it is.
 */
export function Drawer({ open, onClose, title, subtitle, children, width = 600 }: DrawerProps) {
  const titleId = useId()
  const panelRef = useRef<HTMLDivElement>(null)
  const [stage, setStage] = useState<Stage>(open ? 'open' : 'closed')

  useEffect(() => {
    if (open) {
      setStage('open')
      return
    }
    setStage((current) => (current === 'open' ? 'closing' : current))
  }, [open])

  useEffect(() => {
    if (stage !== 'closing') return
    const timer = window.setTimeout(() => setStage('closed'), LEAVE_MS)
    return () => window.clearTimeout(timer)
  }, [stage])

  useEffect(() => {
    if (!open) return
    const previous = document.activeElement as HTMLElement | null
    const { overflow } = document.body.style
    document.body.style.overflow = 'hidden'

    function onKeyDown(event: KeyboardEvent): void {
      if (event.key === 'Escape') {
        event.stopPropagation()
        onClose()
        return
      }
      const panel = panelRef.current
      if (event.key !== 'Tab' || !panel) return
      // Keep focus inside the panel while it is open.
      const items = Array.from(panel.querySelectorAll<HTMLElement>(FOCUSABLE))
      if (!panel.contains(document.activeElement)) {
        event.preventDefault()
        ;(items[0] ?? panel).focus()
        return
      }
      if (items.length === 0) {
        event.preventDefault()
        return
      }
      const first = items[0]
      const last = items[items.length - 1]
      if (event.shiftKey && (document.activeElement === first || document.activeElement === panel)) {
        event.preventDefault()
        last.focus()
      } else if (!event.shiftKey && document.activeElement === last) {
        event.preventDefault()
        first.focus()
      }
    }

    document.addEventListener('keydown', onKeyDown)
    return () => {
      document.removeEventListener('keydown', onKeyDown)
      document.body.style.overflow = overflow
      previous?.focus?.()
    }
  }, [open, onClose])

  // The panel is mounted one render after `open` turns true, so focus moves in once it exists.
  useEffect(() => {
    if (stage !== 'open') return
    const panel = panelRef.current
    if (panel && !panel.contains(document.activeElement)) panel.focus()
  }, [stage])

  if (stage === 'closed') return null
  const leaving = stage === 'closing'

  return createPortal(
    <div className="fixed inset-0 z-40" inert={leaving}>
      <div aria-hidden onClick={onClose} data-state={stage} className="drawer-backdrop absolute inset-0 bg-slate-900/25" />
      <div
        ref={panelRef}
        role="dialog"
        aria-modal="true"
        aria-labelledby={titleId}
        tabIndex={-1}
        data-testid="drawer"
        data-state={stage}
        onTransitionEnd={(event) => {
          if (leaving && event.target === event.currentTarget) setStage('closed')
        }}
        style={{ width: `min(100vw, ${width}px)` }}
        className="drawer-panel absolute inset-y-0 right-0 flex flex-col border-l border-slate-200 bg-slate-50 shadow-pop outline-none"
      >
        <header className="flex items-start justify-between gap-4 border-b border-slate-200 bg-white px-5 py-4">
          <div className="min-w-0">
            <h2 id={titleId} className="text-[17px] leading-6 font-semibold tracking-[-0.017em] text-slate-900">
              {title}
            </h2>
            {subtitle ? <p className="mt-0.5 text-body text-slate-500">{subtitle}</p> : null}
          </div>
          <button
            type="button"
            onClick={onClose}
            aria-label="Close panel"
            className="tx press flex size-7 shrink-0 items-center justify-center rounded text-slate-500 hover:bg-sky-100 hover:text-sky-700"
          >
            <X aria-hidden className="size-4" />
          </button>
        </header>
        <div className="scroll-quiet min-h-0 flex-1 overflow-y-auto px-5 py-4">{children}</div>
      </div>
    </div>,
    document.body,
  )
}
