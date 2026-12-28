import { Info } from 'lucide-react'
import { type ReactNode, useEffect, useId, useRef, useState } from 'react'

export interface InfoTipProps {
  /** Short plain-English explanation shown on hover, focus, or click. */
  text: string
  /** Accessible label for icon-only triggers. */
  label?: string
  /** Optional custom pill/badge trigger; omit to render a compact circular (i) button. */
  children?: ReactNode
  /** Horizontal alignment relative to the trigger so tooltips near card edges stay inside the viewport. */
  align?: 'left' | 'center' | 'right'
  /** Additional classes on the trigger button. */
  className?: string
}

export function InfoTip({
  text,
  label = 'More info',
  children,
  align = 'center',
  className = '',
}: InfoTipProps) {
  const [hovered, setHovered] = useState(false)
  const [pinned, setPinned] = useState(false)
  const wrapperRef = useRef<HTMLSpanElement | null>(null)
  const tipId = useId()
  const open = hovered || pinned

  useEffect(() => {
    if (!pinned) return
    const onPointerDown = (e: PointerEvent) => {
      if (wrapperRef.current && !wrapperRef.current.contains(e.target as Node)) {
        setPinned(false)
      }
    }
    const onKeyDown = (e: KeyboardEvent) => {
      if (e.key === 'Escape') setPinned(false)
    }
    document.addEventListener('pointerdown', onPointerDown)
    document.addEventListener('keydown', onKeyDown)
    return () => {
      document.removeEventListener('pointerdown', onPointerDown)
      document.removeEventListener('keydown', onKeyDown)
    }
  }, [pinned])

  const posClass =
    align === 'left'
      ? 'left-0'
      : align === 'right'
        ? 'right-0'
        : 'left-1/2 -translate-x-1/2'

  return (
    <span
      ref={wrapperRef}
      className="relative inline-flex items-center"
      onMouseEnter={() => setHovered(true)}
      onMouseLeave={() => setHovered(false)}
    >
      <button
        type="button"
        aria-label={children ? undefined : label}
        aria-expanded={open}
        aria-describedby={open ? tipId : undefined}
        onClick={(e) => {
          e.stopPropagation()
          setPinned((prev) => !prev)
        }}
        onBlur={(e) => {
          if (!wrapperRef.current?.contains(e.relatedTarget as Node)) {
            setPinned(false)
          }
        }}
        className={
          children
            ? `inline-flex cursor-pointer items-center gap-1 focus-visible:outline-2 focus-visible:outline-offset-1 focus-visible:outline-sky-700 ${className}`
            : `inline-flex size-4 cursor-pointer items-center justify-center rounded-full text-slate-400 transition-colors hover:bg-slate-200/70 hover:text-sky-700 focus-visible:outline-2 focus-visible:outline-offset-1 focus-visible:outline-sky-700 ${className}`
        }
      >
        {children ?? <Info aria-hidden className="size-3" />}
      </button>

      {open ? (
        <span
          id={tipId}
          role="tooltip"
          className={`absolute bottom-full z-40 mb-1.5 w-60 rounded-lg border border-slate-700/80 bg-slate-900 px-2.5 py-2 text-left text-[11px] leading-relaxed font-normal tracking-normal normal-case text-slate-100 shadow-lg ${posClass}`}
        >
          {text}
        </span>
      ) : null}
    </span>
  )
}
