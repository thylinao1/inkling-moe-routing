// The sections of the open view, shared between the view (which declares them) and the shell
// (which lists them in the left rail, names the current one in the context band, and scrolls to
// one on request).

import {
  createContext,
  useCallback,
  useContext,
  useEffect,
  useMemo,
  useRef,
  useState,
  type ReactNode,
} from 'react'
import { cssVars, lastInputWasKeyboard, pickActiveSection, prefersReducedMotion, revealState, staggerDelay, useActiveBox, useInView } from '../lib/motion'
import { cx } from './cx'
import { SlidingFill } from './SlidingFill'

export interface SectionEntry {
  id: string
  label: string
  element: HTMLElement
}

interface Registry {
  register: (entry: SectionEntry) => () => void
}

interface SectionsState {
  entries: readonly SectionEntry[]
  activeId: string | null
  /** Scrolls to a section. Smooth for a pointer, at once for the keyboard. */
  go: (id: string) => void
}

const RegistryContext = createContext<Registry | null>(null)
const StateContext = createContext<SectionsState>({ entries: [], activeId: null, go: () => {} })

/** How far below the fixed bar a section top has to be before the section counts as current. */
const SPY_OFFSET = 64
/** Longest a requested scroll is given to arrive, where the browser does not report its end. */
const ARRIVE_MS = 1200

function shellTop(): number {
  const raw = getComputedStyle(document.documentElement).getPropertyValue('--shell-top')
  const parsed = Number.parseFloat(raw)
  return Number.isFinite(parsed) ? parsed : 84
}

function inDocumentOrder(entries: readonly SectionEntry[]): SectionEntry[] {
  return [...entries].sort((a, b) => (a.element.compareDocumentPosition(b.element) & Node.DOCUMENT_POSITION_FOLLOWING ? -1 : 1))
}

export function SectionsProvider({ children }: { children: ReactNode }) {
  const [entries, setEntries] = useState<readonly SectionEntry[]>([])
  const [activeId, setActiveId] = useState<string | null>(null)

  const registry = useMemo<Registry>(
    () => ({
      register(entry) {
        setEntries((current) => inDocumentOrder([...current.filter((other) => other.id !== entry.id), entry]))
        return () => setEntries((current) => current.filter((other) => other.element !== entry.element))
      },
    }),
    [],
  )

  // A section the reader asked for stays current until they scroll again. Without this the fill
  // would step through every section the page passes on the way, and a section near the end of
  // the page, which cannot reach the top, would hand over to the last one on arrival.
  const asked = useRef<{ id: string; arrived: boolean } | null>(null)

  useEffect(() => {
    if (entries.length === 0) {
      setActiveId(null)
      return
    }
    let frame = 0
    const measure = (): void => {
      frame = 0
      const tops = entries.map((entry) => entry.element.getBoundingClientRect().top)
      const page = document.documentElement
      const atEnd = window.scrollY > 0 && window.innerHeight + window.scrollY >= page.scrollHeight - 2
      const index = pickActiveSection(tops, shellTop() + SPY_OFFSET, atEnd)
      setActiveId(entries[index]?.id ?? null)
    }
    const onScroll = (): void => {
      if (asked.current) {
        if (!asked.current.arrived) return
        asked.current = null
      }
      if (frame === 0) frame = requestAnimationFrame(measure)
    }
    const onArrive = (): void => {
      if (asked.current) asked.current.arrived = true
    }
    const onResize = (): void => {
      if (frame === 0) frame = requestAnimationFrame(measure)
    }
    if (!asked.current) measure()
    window.addEventListener('scroll', onScroll, { passive: true })
    window.addEventListener('scrollend', onArrive)
    window.addEventListener('resize', onResize)
    return () => {
      if (frame !== 0) cancelAnimationFrame(frame)
      window.removeEventListener('scroll', onScroll)
      window.removeEventListener('scrollend', onArrive)
      window.removeEventListener('resize', onResize)
    }
  }, [entries])

  const go = useCallback(
    (id: string) => {
      const target = entries.find((entry) => entry.id === id)?.element
      if (!target) return
      const byKeyboard = lastInputWasKeyboard()
      const request = { id, arrived: false }
      asked.current = request
      setActiveId(id)
      target.scrollIntoView({ block: 'start', behavior: byKeyboard || prefersReducedMotion() ? 'auto' : 'smooth' })
      window.setTimeout(() => {
        request.arrived = true
      }, ARRIVE_MS)
      // A keyboard reader continues from the section, not from the link that was pressed.
      if (byKeyboard) target.focus({ preventScroll: true })
    },
    [entries],
  )

  const state = useMemo<SectionsState>(() => ({ entries, activeId, go }), [entries, activeId, go])

  return (
    <RegistryContext.Provider value={registry}>
      <StateContext.Provider value={state}>{children}</StateContext.Provider>
    </RegistryContext.Provider>
  )
}

export function useSections(): SectionsState {
  return useContext(StateContext)
}

interface SectionProps {
  /** Short, unique within the view. */
  id: string
  /** Name in the section list. One to three words, sentence case. */
  label: string
  children: ReactNode
  className?: string
  /** Position among the sections that are on screen together, for a staggered entrance. */
  order?: number
  /** Leave the section out of the entrance, for content that must be readable at once. */
  still?: boolean
  testId?: string
}

/**
 * One named part of a view: a band across the full width of the page. It appears in the section
 * list, can be scrolled to, and rises into place the first time it is seen.
 *
 * Cards that sit side by side belong to one section. Pass `still` to that section and wrap each
 * card in a Reveal with its own order, so the cards arrive one after the other.
 */
export function Section({ id, label, children, className, order = 0, still = false, testId }: SectionProps) {
  const registry = useContext(RegistryContext)
  const node = useRef<HTMLDivElement | null>(null)
  const [viewRef, seen] = useInView<HTMLDivElement>()

  const setNode = useCallback(
    (element: HTMLDivElement | null) => {
      node.current = element
      viewRef(element)
    },
    [viewRef],
  )

  useEffect(() => {
    if (!registry || !node.current) return
    return registry.register({ id, label, element: node.current })
  }, [registry, id, label])

  return (
    <div
      ref={setNode}
      tabIndex={-1}
      data-section={id}
      data-testid={testId}
      data-reveal={still ? undefined : revealState(seen)}
      style={still || order === 0 ? undefined : cssVars({ '--reveal-delay': `${staggerDelay(order)}ms` })}
      className={cx('min-w-0 outline-none', still ? null : 'reveal', className)}
    >
      {children}
    </div>
  )
}

interface RevealProps {
  children: ReactNode
  className?: string
  /** Position in a group that enters together. */
  order?: number
  as?: 'div' | 'li' | 'span'
  testId?: string
}

/** Content that rises into place the first time it is seen, without being a named section. */
export function Reveal({ children, className, order = 0, as: Tag = 'div', testId }: RevealProps) {
  const [ref, seen] = useInView<HTMLElement>()
  return (
    <Tag
      ref={ref as never}
      data-testid={testId}
      data-reveal={revealState(seen)}
      style={order === 0 ? undefined : cssVars({ '--reveal-delay': `${staggerDelay(order)}ms` })}
      className={cx('reveal', className)}
    >
      {children}
    </Tag>
  )
}

interface SectionLinksProps {
  /** rail: stacked, for the left column. row: inline, under the view title. */
  layout: 'rail' | 'row'
  className?: string
}

/** The section list. The fill behind the current section slides as the reader scrolls. */
export function SectionLinks({ layout, className }: SectionLinksProps) {
  const { entries, activeId, go } = useSections()
  const { ref, box, settled } = useActiveBox<HTMLUListElement>('[aria-current="location"]', [activeId, entries.length, layout])
  if (entries.length < 2) return null
  const list = layout === 'rail' ? 'flex flex-col gap-0.5' : 'flex flex-wrap gap-1'
  const item = cx('rounded-full text-left whitespace-nowrap', layout === 'rail' ? 'block w-full px-3 py-1.5 text-[13px]' : 'px-2.5 py-1 text-xs')
  return (
    <nav aria-label="On this page" className={className}>
      <div className="relative isolate">
        <ul ref={ref} className={list}>
          {entries.map((entry) => (
            <li key={entry.id} className={layout === 'rail' ? undefined : 'flex'}>
              <button type="button" aria-current={entry.id === activeId ? 'location' : undefined} onClick={() => go(entry.id)} className={cx('tx', item, 'text-slate-500 hover:text-sky-700')}>
                {entry.label}
              </button>
            </li>
          ))}
        </ul>
        <SlidingFill box={box} instant={!settled} radius={999} className={cx(list, 'bg-sky-100')}>
          {entries.map((entry) => (
            <span key={entry.id} className={cx(item, 'text-sky-800')}>
              {entry.label}
            </span>
          ))}
        </SlidingFill>
      </div>
    </nav>
  )
}
