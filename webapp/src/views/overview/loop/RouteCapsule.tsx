import { INK, scoreColor } from '../../../lib/colors'
import { fmt } from '../../../lib/format'
import { cssVars } from '../../../lib/motion'
import { coordLabel } from '../../../lib/visits'
import { cx } from '../../../ui'
import { CELL_HEIGHT, type LoopCapsule } from './loopLayout'

const CAPSULE_FILL = 'rgba(226, 232, 240, 0.7)'

export type CellState = 'pinned' | 'hovered' | 'linked' | 'none'

/** The same rings as on the visit rail of the 48-visit chart. */
const RING: Record<CellState, string | undefined> = {
  pinned: `0 0 0 2px ${INK[900]}`,
  hovered: `0 0 0 1.5px ${INK[500]}`,
  linked: '0 0 0 1.5px #0ea5e9',
  none: undefined,
}

interface RouteCapsuleProps {
  capsule: LoopCapsule
  /** Mean explanation score per visit. */
  scores: readonly number[]
  scoreMedian: number
  /** The one cell that is in the tab order. */
  tabStop: number
  isEnabled: (visit: number) => boolean
  stateOf: (visit: number) => CellState
  onHover: (visit: number | null) => void
  onToggle: (visit: number) => void
}

/** One block of six visits. */
export function RouteCapsule({ capsule, scores, scoreMedian, tabStop, isEnabled, stateOf, onHover, onToggle }: RouteCapsuleProps) {
  const visits = capsule.cells.map((cell) => cell.visit)
  return (
    <div
      role="group"
      aria-label={`${capsule.span.label}, block ${capsule.block}, visits ${visits[0]} to ${visits[visits.length - 1]}`}
      onMouseLeave={() => onHover(null)}
      className="absolute rounded-[9px]"
      style={{ left: capsule.x, top: capsule.y, width: capsule.width, height: capsule.height, background: CAPSULE_FILL }}
    >
      {capsule.cells.map(({ visit, x, y, width, order }) => {
        const enabled = isEnabled(visit)
        const state = enabled ? stateOf(visit) : 'none'
        return (
          <button
            key={visit}
            type="button"
            data-visit={visit}
            disabled={!enabled}
            aria-label={`${coordLabel(visit)}, explanation score ${fmt(scores[visit], 3)}`}
            aria-pressed={state === 'pinned'}
            tabIndex={visit === tabStop ? 0 : -1}
            onClick={() => onToggle(visit)}
            onMouseEnter={() => onHover(visit)}
            onFocus={() => onHover(visit)}
            onBlur={() => onHover(null)}
            className={cx(
              'cell-in tx press num absolute flex items-center justify-center p-0 text-xs leading-none',
              enabled ? (state === 'pinned' ? 'font-bold text-slate-900' : 'font-semibold text-slate-600') : 'font-medium text-slate-400',
              enabled && 'hover:text-slate-900',
            )}
            style={{
              ...cssVars({ '--i': order, '--draw-delay': `${capsule.delay}ms` }),
              left: x,
              top: y,
              width,
              height: CELL_HEIGHT,
              borderRadius: 5,
              background: enabled ? scoreColor(scores[visit], scoreMedian) : 'transparent',
              boxShadow: RING[state],
              zIndex: state === 'none' ? undefined : 1,
            }}
          >
            {visit}
          </button>
        )
      })}
    </div>
  )
}
