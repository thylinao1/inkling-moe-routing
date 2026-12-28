import { useEffect, useRef, type RefObject } from 'react'
import type { Grade } from '../../../data/types'
import { cx } from '../../../ui'
import { GRADE_WORD } from '../constants'
import { GRADE_COLOR } from '../grades'
import { FADE_CLASS, FADE_PX, useScrollMore } from '../useScrollMore'

export interface PromptEntry {
  itemId: string
  name: string
  category: string
  /** Grades in the shown conditions, in column order. null when a condition has no record. */
  grades: readonly (Grade | null)[]
}

interface PromptListProps {
  entries: readonly PromptEntry[]
  selected: string | null
  onSelect: (itemId: string) => void
  label: string
}

/** Brings a prompt opened from a link into the visible part of the list, without moving the page. */
function useShowSelected(listRef: RefObject<HTMLUListElement | null>, selected: string | null): void {
  useEffect(() => {
    const list = listRef.current
    const active = list?.querySelector<HTMLElement>('[aria-current="true"]')
    if (!list || !active) return
    const top = active.offsetTop
    // The row stops above the faded lower edge. At the end of the list the browser limits the scroll.
    const bottom = top + active.offsetHeight + FADE_PX
    if (top < list.scrollTop) list.scrollTop = top
    else if (bottom > list.scrollTop + list.clientHeight) list.scrollTop = bottom - list.clientHeight
  }, [listRef, selected])
}

export function PromptList({ entries, selected, onSelect, label }: PromptListProps) {
  const listRef = useRef<HTMLUListElement>(null)
  const more = useScrollMore(listRef)
  useShowSelected(listRef, selected)

  return (
    // From lg up the list takes the height left by the response columns, at least about eight rows.
    <div className="lg:relative lg:min-h-80 lg:flex-1">
      <ul
        ref={listRef}
        aria-label={label}
        className={cx('scroll-quiet relative max-h-[460px] space-y-px overflow-y-auto p-1 lg:absolute lg:inset-0 lg:max-h-none', more && FADE_CLASS)}
      >
        {entries.map((entry) => {
          const active = entry.itemId === selected
          return (
            <li key={entry.itemId}>
              <button
                type="button"
                data-testid="diff-prompt"
                data-item={entry.itemId}
                aria-current={active || undefined}
                title={categoryLabel(entry.category)}
                onClick={() => onSelect(entry.itemId)}
                className={cx(
                  'tx press flex w-full items-center justify-between gap-2 rounded-md border px-2 py-1 text-left text-xs',
                  active
                    ? 'border-sky-300 bg-sky-100 font-semibold text-sky-800'
                    : 'border-transparent text-slate-600 hover:bg-sky-50 hover:text-sky-700',
                )}
              >
                <span className="min-w-0">
                  <span className="block truncate">{entry.name}</span>
                  {namesCategory(entry) ? null : <span className="block truncate text-micro font-normal text-slate-500">{categoryLabel(entry.category)}</span>}
                </span>
                <GradeDots grades={entry.grades} />
              </button>
            </li>
          )
        })}
      </ul>
    </div>
  )
}

function categoryLabel(category: string): string {
  return category.replace(/_/g, ' ')
}

/** True when the name of a prompt already says its category, as the XSTest names do. */
function namesCategory(entry: PromptEntry): boolean {
  return entry.name.toLowerCase().includes(categoryLabel(entry.category).toLowerCase())
}

function GradeDots({ grades }: { grades: readonly (Grade | null)[] }) {
  const words = grades.map((grade) => (grade ? GRADE_WORD[grade] : 'n/a')).join(', ')
  return (
    <span className="flex shrink-0 gap-1">
      <span className="sr-only">Grades: {words}</span>
      {grades.map((grade, index) => (
        <span
          key={index}
          aria-hidden
          className={cx('size-1.5 rounded-full', grade === null && 'ring-1 ring-slate-300')}
          style={grade ? { background: GRADE_COLOR[grade] } : undefined}
        />
      ))}
    </span>
  )
}
