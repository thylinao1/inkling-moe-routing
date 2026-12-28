// A kit Plot with one hover and focus target per column, for the plots whose x-axis is not the
// 48 visits. The targets are html elements above the svg, so each has a readable name.

import { useCallback, useRef, useState, type KeyboardEvent, type ReactNode, type RefObject } from 'react'
import { Plot, useMeasure, type Margin } from '../../charts'
import { lastInputWasKeyboard } from '../../lib/motion'
import { cx } from '../../ui'

export interface PlotColumn {
  key: number
  /** Left edge and width inside the plot area, in px. */
  x: number
  width: number
  /** Everything plotted in this column, as text. */
  label: string
}

export interface ColumnHover {
  index: number
  /** Centre of the column and top of the plot, relative to the container. */
  x: number
  top: number
  containerWidth: number
}

export interface ColumnHoverState {
  containerRef: RefObject<HTMLDivElement | null>
  hover: ColumnHover | null
  enter: (index: number, target: Element) => void
  leave: () => void
}

/** Hover state shared by one or more ColumnPlots inside the same positioned container. */
export function useColumnHover(): ColumnHoverState {
  const containerRef = useRef<HTMLDivElement | null>(null)
  const [hover, setHover] = useState<ColumnHover | null>(null)
  const enter = useCallback((index: number, target: Element) => {
    const container = containerRef.current?.getBoundingClientRect()
    if (!container) return
    const box = target.getBoundingClientRect()
    setHover({ index, x: box.left + box.width / 2 - container.left, top: box.top - container.top, containerWidth: container.width })
  }, [])
  const leave = useCallback(() => setHover(null), [])
  return { containerRef, hover, enter, leave }
}

const CARD_OFFSET = 14

/** Hover card in the style of the VisitChart card. It follows the column with a transform. */
export function HoverCard({ hover, width = 216, children }: { hover: ColumnHover; width?: number; children: ReactNode }) {
  const fitsRight = hover.x + CARD_OFFSET + width <= hover.containerWidth
  const left = fitsRight ? hover.x + CARD_OFFSET : Math.max(0, hover.x - CARD_OFFSET - width)
  return (
    <div
      // A card that changes side is mounted again, so it does not cross the pointer.
      key={fitsRight ? 'right' : 'left'}
      className={cx(
        'pointer-events-none absolute top-0 left-0 z-20 rounded-md border border-slate-200 bg-white px-2.5 py-2 text-mini leading-snug shadow-lift',
        !lastInputWasKeyboard() && 'hover-card',
      )}
      style={{ width, transform: `translate(${Math.round(left)}px, ${Math.round(hover.top + 6)}px)` }}
    >
      {children}
    </div>
  )
}

function moveColumnFocus(event: KeyboardEvent<HTMLElement>): void {
  if (!['ArrowLeft', 'ArrowRight', 'Home', 'End'].includes(event.key)) return
  const items = Array.from(event.currentTarget.querySelectorAll<HTMLElement>('[data-column]'))
  const index = items.indexOf(document.activeElement as HTMLElement)
  const target = {
    Home: 0,
    End: items.length - 1,
    ArrowRight: Math.min(items.length - 1, index + 1),
    ArrowLeft: Math.max(0, index - 1),
  }[event.key]
  event.preventDefault()
  if (target !== undefined) items[target]?.focus()
}

interface ColumnPlotProps {
  height: number
  margin: Margin
  ariaLabel: string
  columns: (innerWidth: number) => readonly PlotColumn[]
  state: ColumnHoverState
  /** Leave the columns out of the tab order when a neighbouring plot already offers them. */
  pointerOnly?: boolean
  children: (size: { width: number; height: number }) => ReactNode
}

export function ColumnPlot({ height, margin, ariaLabel, columns, state, pointerOnly = false, children }: ColumnPlotProps) {
  const [ref, width] = useMeasure<HTMLDivElement>()
  const innerWidth = Math.max(0, width - margin.left - margin.right)
  const innerHeight = Math.max(0, height - margin.top - margin.bottom)
  const items = innerWidth > 0 ? columns(innerWidth) : []
  const { enter, leave } = state
  return (
    <div ref={ref} className="relative">
      <Plot height={height} margin={margin} ariaLabel={ariaLabel}>
        {children}
      </Plot>
      <div
        role={pointerOnly ? undefined : 'group'}
        aria-label={pointerOnly ? undefined : `Values: ${ariaLabel}`}
        aria-hidden={pointerOnly || undefined}
        onKeyDown={pointerOnly ? undefined : moveColumnFocus}
        onMouseLeave={leave}
        className="absolute"
        style={{ left: margin.left, top: margin.top, width: innerWidth, height: innerHeight }}
      >
        {items.map((column, index) => (
          <div
            key={column.key}
            data-column={column.key}
            role={pointerOnly ? undefined : 'img'}
            aria-label={pointerOnly ? undefined : column.label}
            tabIndex={pointerOnly ? undefined : index === 0 ? 0 : -1}
            onMouseEnter={(event) => enter(index, event.currentTarget)}
            onFocus={pointerOnly ? undefined : (event) => enter(index, event.currentTarget)}
            onBlur={pointerOnly ? undefined : leave}
            className="absolute inset-y-0"
            style={{ left: column.x, width: column.width }}
          />
        ))}
      </div>
    </div>
  )
}
