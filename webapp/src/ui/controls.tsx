import { ChevronDown, ChevronLeft, ChevronRight, Search, X } from 'lucide-react'
import { useId, useRef, useState, type KeyboardEvent, type ReactNode } from 'react'
import { lastInputWasKeyboard, useActiveBox } from '../lib/motion'
import { cx } from './cx'
import { SlidingFill } from './SlidingFill'

/* ------------------------------------------------------------------ */
/* Pills: a row of options where one is active                         */
/* ------------------------------------------------------------------ */

export interface Option<T extends string | number> {
  value: T
  label: ReactNode
  /** Plain-text name for assistive technology when the label is not plain text. */
  ariaLabel?: string
  /** Short explanation shown as the native tooltip. */
  title?: string
  disabled?: boolean
}

/**
 * The count at the end of a filter pill. A pill is drawn twice, once inside the selection fill,
 * so only the colours differ there and both copies keep the same box.
 */
export function PillCount({ children }: { children: ReactNode }) {
  return (
    <span className="num ml-1.5 inline-block rounded bg-slate-900/8 px-1 text-micro text-slate-600 [.slide-fill_&]:bg-white/10 [.slide-fill_&]:text-white">
      {children}
    </span>
  )
}

function moveFocus(event: KeyboardEvent<HTMLElement>): void {
  const keys = ['ArrowRight', 'ArrowDown', 'ArrowLeft', 'ArrowUp', 'Home', 'End']
  if (!keys.includes(event.key)) return
  const items = Array.from(
    event.currentTarget.querySelectorAll<HTMLElement>('[data-roving]:not([disabled])'),
  )
  if (items.length === 0) return
  const current = items.indexOf(document.activeElement as HTMLElement)
  let next = current
  if (event.key === 'Home') next = 0
  else if (event.key === 'End') next = items.length - 1
  else if (event.key === 'ArrowRight' || event.key === 'ArrowDown') next = (current + 1) % items.length
  else next = (current - 1 + items.length) % items.length
  event.preventDefault()
  items[next].focus()
  items[next].click()
}

interface ChoiceProps<T extends string | number> {
  options: readonly Option<T>[]
  value: T
  onChange: (value: T) => void
  /** Accessible name of the group. */
  label: string
  className?: string
  size?: 'sm' | 'md'
}

interface ChoiceStyle {
  /** Layout of the group. Repeated on the selection layer, so keep position and margin out of it. */
  group: string
  /** Fill of the selection layer. */
  fill: string
  /** Corner radius of the selection in px. */
  radius: number
  /** Geometry of one item: the same on the item and on its copy in the selection layer. */
  item: (size: 'sm' | 'md') => string
  /** Look of the label inside the selection. */
  on: string
  /** Look of an item that is not selected. */
  off: string
  lifted?: boolean
}

const PILLS: ChoiceStyle = {
  group: 'flex flex-wrap gap-1.5',
  fill: 'bg-sky-700',
  radius: 999,
  item: (size) => cx('rounded-full border', size === 'sm' ? 'px-2.5 py-0.5 text-mini' : 'px-3 py-1 text-xs'),
  on: 'border-transparent text-white',
  off: 'border-slate-200 bg-white text-slate-600 hover:border-sky-200 hover:bg-sky-100 hover:text-sky-700',
}

const SEGMENTED: ChoiceStyle = {
  group: 'inline-flex rounded-md p-0.5',
  fill: 'bg-white',
  radius: 5,
  item: (size) => cx('rounded-[5px]', size === 'sm' ? 'px-2 py-0.5 text-mini' : 'px-2.5 py-1 text-xs'),
  on: 'text-slate-900',
  off: 'text-slate-500 hover:text-slate-800',
  lifted: true,
}

/**
 * A radio group. The selected state is one layer over the whole group, clipped to the chosen
 * item, so the selection slides from one item to the next. Under the arrow keys it jumps.
 */
function Choice<T extends string | number>({ options, value, onChange, label, className, size = 'md', look }: ChoiceProps<T> & { look: ChoiceStyle }) {
  const { ref, box, settled } = useActiveBox<HTMLDivElement>('[aria-checked="true"]', [value, options.length, size])
  const item = cx('font-medium whitespace-nowrap', look.item(size))
  return (
    <div ref={ref} role="radiogroup" aria-label={label} onKeyDown={moveFocus} className={cx('relative isolate', look.group, look === SEGMENTED && 'bg-slate-100', className)}>
      {options.map((option) => {
        const active = option.value === value
        return (
          <button
            key={String(option.value)}
            type="button"
            role="radio"
            data-roving
            aria-checked={active}
            aria-label={option.ariaLabel}
            title={option.title}
            disabled={option.disabled}
            tabIndex={active ? 0 : -1}
            onClick={() => onChange(option.value)}
            className={cx('tx press', item, look.off, option.disabled && 'pointer-events-none opacity-40')}
          >
            {option.label}
          </button>
        )
      })}
      <SlidingFill box={box} instant={!settled || lastInputWasKeyboard()} radius={look.radius} className={cx(look.group, look.fill)} lifted={look.lifted}>
        {options.map((option) => (
          <span key={String(option.value)} className={cx(item, look.on)}>
            {option.label}
          </span>
        ))}
      </SlidingFill>
    </div>
  )
}

/**
 * Pill row for choosing one of several options (metrics, prompts, filters), in the shape of
 * Neuronpedia's navigation pills: the chosen one is filled sky. Arrow keys move between pills.
 */
export function Pills<T extends string | number>(props: ChoiceProps<T>) {
  return <Choice {...props} look={PILLS} />
}

/**
 * Segmented control: a slate track with one raised segment. Use for switching between two to
 * four modes of the same panel.
 */
export function Segmented<T extends string | number>(props: ChoiceProps<T>) {
  return <Choice {...props} look={SEGMENTED} />
}

/* ------------------------------------------------------------------ */
/* Search input                                                        */
/* ------------------------------------------------------------------ */

interface SearchInputProps {
  value: string
  onChange: (value: string) => void
  placeholder: string
  /** Accessible name. */
  label: string
  className?: string
}

export function SearchInput({ value, onChange, placeholder, label, className }: SearchInputProps) {
  const ref = useRef<HTMLInputElement>(null)
  return (
    <div className={cx('relative', className)}>
      <Search aria-hidden className="pointer-events-none absolute top-1/2 left-2.5 size-3.5 -translate-y-1/2 text-slate-400" />
      <input
        ref={ref}
        type="search"
        value={value}
        aria-label={label}
        placeholder={placeholder}
        onChange={(event) => onChange(event.target.value)}
        className="tx h-8 w-full rounded border border-slate-300 bg-white pr-7 pl-8 text-xs text-slate-800 placeholder:text-slate-400 hover:border-slate-400 focus-visible:border-sky-600 focus-visible:outline-1 focus-visible:outline-offset-0 [&::-webkit-search-cancel-button]:hidden"
      />
      {value !== '' ? (
        <button
          type="button"
          aria-label="Clear search"
          onClick={() => {
            onChange('')
            ref.current?.focus()
          }}
          className="tx absolute top-1/2 right-1.5 flex size-5 -translate-y-1/2 items-center justify-center rounded text-slate-400 hover:bg-slate-100 hover:text-slate-700"
        >
          <X aria-hidden className="size-3" />
        </button>
      ) : null}
    </div>
  )
}

/* ------------------------------------------------------------------ */
/* Buttons                                                             */
/* ------------------------------------------------------------------ */

interface ButtonProps {
  children: ReactNode
  onClick?: () => void
  className?: string
  /**
   * muted: the slate action button of Neuronpedia, which turns sky under the pointer.
   * quiet: a text button for secondary actions inside a card.
   * accent: filled sky, for the one action a pane is about.
   */
  tone?: 'quiet' | 'muted' | 'accent'
  size?: 'sm' | 'md'
  ariaLabel?: string
  ariaExpanded?: boolean
  ariaControls?: string
  title?: string
  disabled?: boolean
}

export function Button({ children, onClick, className, tone = 'muted', size = 'md', ariaLabel, ariaExpanded, ariaControls, title, disabled }: ButtonProps) {
  return (
    <button
      type="button"
      onClick={onClick}
      disabled={disabled}
      aria-label={ariaLabel}
      aria-expanded={ariaExpanded}
      aria-controls={ariaControls}
      title={title}
      className={cx(
        'tx press inline-flex items-center gap-1.5 rounded font-medium tracking-[0.02em] whitespace-nowrap uppercase disabled:pointer-events-none disabled:opacity-40',
        size === 'sm' ? 'h-6 px-2 text-micro' : 'h-8 px-3 text-mini',
        tone === 'muted' && 'bg-slate-200 text-slate-600 hover:bg-sky-700 hover:text-white',
        tone === 'quiet' && 'text-sky-700 hover:bg-sky-100',
        tone === 'accent' && 'bg-sky-700 text-white hover:bg-sky-800',
        className,
      )}
    >
      {children}
    </button>
  )
}

/* ------------------------------------------------------------------ */
/* Stepper                                                             */
/* ------------------------------------------------------------------ */

interface StepperProps {
  /** Small capitals above the value: what is being stepped through. */
  label: string
  /** The current value, already formatted. */
  value: ReactNode
  onPrev?: () => void
  onNext?: () => void
  /** Names of the neighbours for assistive technology, for example "Visit 34". */
  prevLabel?: string
  nextLabel?: string
  className?: string
  testId?: string
}

/**
 * The selector of the Neuronpedia feature page: a bordered mono value under a small label, with
 * a step back and a step forward. A step that is not available is passed as undefined. Its button
 * is then marked as unavailable but stays focusable, so the keyboard focus is not dropped at the
 * end of a range.
 */
export function Stepper({ label, value, onPrev, onNext, prevLabel, nextLabel, className, testId }: StepperProps) {
  const arrow = 'tx press flex h-10 w-7 items-center justify-center text-slate-400 hover:bg-sky-100 hover:text-sky-700 aria-disabled:pointer-events-none aria-disabled:opacity-30'
  return (
    <div data-testid={testId} className={cx('inline-flex items-stretch overflow-hidden rounded border border-slate-300 bg-white', className)}>
      <button type="button" onClick={onPrev} aria-disabled={!onPrev} aria-label={prevLabel ?? `Previous ${label.toLowerCase()}`} className={cx(arrow, 'border-r border-slate-200')}>
        <ChevronLeft aria-hidden className="size-3.5" />
      </button>
      <div className="flex min-w-24 flex-col items-center justify-center px-3 leading-none">
        <span className="text-[9px] font-medium tracking-[0.06em] text-slate-500 uppercase">{label}</span>
        <span className="num mt-1 text-xs font-medium whitespace-nowrap text-sky-700">{value}</span>
      </div>
      <button type="button" onClick={onNext} aria-disabled={!onNext} aria-label={nextLabel ?? `Next ${label.toLowerCase()}`} className={cx(arrow, 'border-l border-slate-200')}>
        <ChevronRight aria-hidden className="size-3.5" />
      </button>
    </div>
  )
}

/* ------------------------------------------------------------------ */
/* Disclosure                                                          */
/* ------------------------------------------------------------------ */

interface DisclosureProps {
  summary: ReactNode
  children: ReactNode
  defaultOpen?: boolean
  className?: string
}

/** Collapsible block, used for long text such as thinking traces. */
export function Disclosure({ summary, children, defaultOpen = false, className }: DisclosureProps) {
  const [open, setOpen] = useState(defaultOpen)
  const id = useId()
  return (
    <div className={className}>
      <button
        type="button"
        aria-expanded={open}
        aria-controls={id}
        onClick={() => setOpen((value) => !value)}
        className="tx flex w-full items-center gap-1.5 rounded py-1 text-left text-xs font-medium text-slate-600 hover:text-sky-700"
      >
        <ChevronDown aria-hidden className={cx('size-3.5 shrink-0 text-slate-400 transition-transform duration-200 ease-out', !open && '-rotate-90')} />
        <span className="min-w-0 flex-1">{summary}</span>
      </button>
      <div id={id} hidden={!open}>
        {open ? <div className="rise-in">{children}</div> : null}
      </div>
    </div>
  )
}
