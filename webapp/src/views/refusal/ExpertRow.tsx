import { Check } from 'lucide-react'
import type { RefusalExpert } from '../../data/types'
import { INK, REFUSAL } from '../../lib/colors'
import { expertTag, fmtInt, fmtP, fmtPct, fmtPp, fmtSigned } from '../../lib/format'
import { cssVars, lastInputWasKeyboard } from '../../lib/motion'
import { CoordTag, cx, ExpertTag } from '../../ui'
import { AtlasLink } from './AtlasLink'

/** Rows that arrive one after the other when the table is first seen. */
const ENTRANCE_ROWS = 14
const BAR_START_MS = 120
const BAR_STEP_MS = 45

const CELL = 'border-b border-slate-100 px-3 py-1.5'
const NUMBER = `num ${CELL} text-right text-slate-700`

interface ExpertRowProps {
  row: RefusalExpert
  /** Position in the list by absolute effect size. */
  rank: number
  /** Position on screen, which staggers the first view. */
  index: number
  /** Largest absolute effect size of the list, the end of the bar scale. */
  bound: number
  pinned: boolean
  inAtlas: boolean
  /** True until the reader first sorts, filters or changes the locus. */
  entering: boolean
}

export function ExpertRow({ row, rank, index, bound, pinned, inAtlas, entering }: ExpertRowProps) {
  const arrives = entering && index < ENTRANCE_ROWS
  return (
    <tr
      data-testid="refusal-row"
      data-pinned={pinned || undefined}
      style={arrives ? cssVars({ '--i': index }) : undefined}
      className={cx('transition-colors duration-150 hover:bg-sky-50', arrives && 'rise-in', pinned && 'bg-slate-100')}
    >
      <td className={cx(CELL, 'num text-right text-mini text-slate-500', pinned && 'shadow-[inset_2px_0_0_var(--color-slate-900)]')}>{fmtInt(rank)}</td>
      <th scope="row" className={cx(CELL, 'text-left font-normal')}>
        <CoordTag visit={row.visit} className={pinned ? 'font-semibold' : undefined} />
      </th>
      <td className={CELL}>
        {inAtlas ? (
          <AtlasLink visit={row.visit} expert={row.expert} ariaLabel={`${expertTag(row.expert)} at V${row.visit} in the atlas`}>
            <ExpertTag expert={row.expert} className="font-medium" />
          </AtlasLink>
        ) : (
          <ExpertTag expert={row.expert} className="font-medium text-slate-700" />
        )}
      </td>
      <td className={CELL}>
        <div className="flex items-center justify-end gap-3">
          <EffectBar value={row.cohens_dz} bound={bound} entering={entering} delayMs={BAR_START_MS + Math.min(index, ENTRANCE_ROWS) * BAR_STEP_MS} />
          <span className="num w-11 text-right font-medium text-slate-900">{fmtSigned(row.cohens_dz, 2)}</span>
        </div>
      </td>
      <td className={NUMBER}>{fmtSigned(row.mean_logit_diff, 2)}</td>
      <td className={NUMBER}>{fmtPct(row.sel_rate_harmful, 1)}</td>
      <td className={NUMBER}>{fmtPct(row.sel_rate_benign, 1)}</td>
      <td className={NUMBER}>{fmtPp(row.sel_rate_delta)}</td>
      <td className={NUMBER}>{fmtP(row.q_value)}</td>
      <td className={cx(CELL, 'text-center')}>
        {row.beats_ctrl_p99 ? (
          <Check role="img" aria-label="Beats the control 99th percentile" aria-hidden={false} className="inline size-3.5 text-slate-700" />
        ) : (
          <span className="text-slate-500">no</span>
        )}
      </td>
    </tr>
  )
}

interface EffectBarProps {
  value: number
  bound: number
  entering: boolean
  delayMs: number
}

/** Bar from a zero line: red to the right (higher on harmful), slate to the left. */
function EffectBar({ value, bound, entering, delayMs }: EffectBarProps) {
  const share = bound > 0 ? Math.min(Math.abs(value), bound) / bound : 0
  const positive = value >= 0
  return (
    <span aria-hidden className="relative h-2.5 w-28 shrink-0">
      <span className="absolute inset-y-0 left-1/2 w-px bg-slate-300" />
      {/* A full half-width bar scaled to the value, from the zero line. */}
      <span
        className={cx(
          'absolute inset-y-0.5 w-1/2 rounded-[2px]',
          // A change of locus made from the keyboard is applied at once.
          !lastInputWasKeyboard() && 'transition-transform duration-[240ms] ease-out',
          positive ? 'left-1/2 origin-left' : 'right-1/2 origin-right',
          entering && 'grow-x',
        )}
        style={{
          ...cssVars({ '--grow-origin': positive ? 'left' : 'right', '--grow-delay': `${delayMs}ms` }),
          transform: `scaleX(${share})`,
          background: positive ? REFUSAL.fill : INK[400],
        }}
      />
    </span>
  )
}
