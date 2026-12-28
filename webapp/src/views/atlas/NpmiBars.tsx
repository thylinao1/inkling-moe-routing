import { INK } from '../../lib/colors'
import { fmt } from '../../lib/format'
import { cssVars } from '../../lib/motion'
import { cx, Swap } from '../../ui'
import { DomainMark } from './parts'

export interface NpmiItem {
  domain: string
  value: number
  /** The dominant domain of the expert. */
  emphasis: boolean
}

interface NpmiBarsProps {
  items: readonly NpmiItem[]
  /** Largest magnitude on the axis. */
  bound: number
  selection: string
  ariaLabel: string
}

const LABEL_WIDTH = 100
const ROW_DELAY_MS = 35
const FIRST_DELAY_MS = 160

/**
 * Horizontal bars around a zero line, one row per domain. Each row holds a full half-width bar on
 * both sides of zero and scales the one on the side of its value, so a change of expert moves the
 * bars by transform, also across zero.
 */
export function NpmiBars({ items, bound, selection, ariaLabel }: NpmiBarsProps) {
  return (
    <div role="img" aria-label={ariaLabel} className="space-y-1">
      {items.map((item, index) => {
        const share = bound > 0 ? Math.min(1, Math.abs(item.value) / bound) : 0
        const positive = item.value >= 0
        const delay = `${FIRST_DELAY_MS + index * ROW_DELAY_MS}ms`
        const opacity = item.emphasis ? 1 : 0.7
        return (
          <div key={item.domain} className="flex items-center gap-2 text-mini">
            <span className={cx('shrink-0 truncate', item.emphasis ? 'font-semibold text-slate-900' : 'text-slate-600')} style={{ width: LABEL_WIDTH }}>
              <DomainMark domain={item.domain} />
            </span>
            <span className="relative h-2.5 flex-1">
              <span className="absolute inset-y-0 left-1/2 w-px bg-slate-300" />
              <span
                className="atlas-bar grow-x absolute inset-y-0.5 left-1/2 w-1/2 rounded-[2px]"
                style={{ ...cssVars({ '--grow-origin': 'left', '--grow-delay': delay }), transform: `scaleX(${positive ? share : 0})`, background: INK[700], opacity }}
              />
              <span
                className="atlas-bar grow-x absolute inset-y-0.5 right-1/2 w-1/2 rounded-[2px]"
                style={{ ...cssVars({ '--grow-origin': 'right', '--grow-delay': delay }), transform: `scaleX(${positive ? 0 : share})`, background: INK[400], opacity }}
              />
            </span>
            <span className={cx('num w-11 shrink-0 text-right', item.emphasis ? 'font-semibold text-slate-900' : 'text-slate-600')}>
              <Swap id={selection}>{fmt(item.value, 2)}</Swap>
            </span>
          </div>
        )
      })}
    </div>
  )
}
