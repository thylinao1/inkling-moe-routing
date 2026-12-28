// Small inline marks used inside tables, cards and summary cells.

import { scaleLinear } from 'd3-scale'
import { INK, PASS, PASS_TEXT, SCORE_SCALE_CSS } from '../lib/colors'
import { fmt, fmtPct } from '../lib/format'
import { cx } from '../ui/cx'

interface PassShareBarProps {
  /** Share of activations on pass 1, 2 and 3. Should sum to about 1. */
  shares: readonly [number, number, number]
  height?: number
  className?: string
  /** Print the percentages under the bar. */
  showValues?: boolean
}

/** Three-segment bar: how an expert's activations split across the three passes. */
export function PassShareBar({ shares, height = 8, className, showValues = false }: PassShareBarProps) {
  const total = shares[0] + shares[1] + shares[2]
  const parts = shares.map((share) => (total > 0 ? share / total : 0))
  const label = `Pass 1 ${fmtPct(shares[0], 0)}, pass 2 ${fmtPct(shares[1], 0)}, pass 3 ${fmtPct(shares[2], 0)}`
  return (
    <div className={className}>
      <div role="img" aria-label={label} title={label} className="wipe-x flex w-full gap-px overflow-hidden rounded-full bg-slate-100" style={{ height }}>
        {parts.map((part, index) => (
          <div key={index} style={{ width: `${part * 100}%`, background: PASS[(index + 1) as 1 | 2 | 3] }} />
        ))}
      </div>
      {showValues ? (
        <div className="num mt-1 flex justify-between text-micro">
          {shares.map((share, index) => (
            <span key={index} style={{ color: PASS_TEXT[(index + 1) as 1 | 2 | 3] }}>
              P{index + 1} {fmtPct(share, 0)}
            </span>
          ))}
        </div>
      ) : null}
    </div>
  )
}

interface MeterProps {
  /** Value in the unit of `max`. */
  value: number
  max?: number
  color?: string
  height?: number
  className?: string
  /** Background class of the empty part of the bar. */
  track?: string
  ariaLabel?: string
}

/** True when the caller sets a width class, so the default full width must not compete with it. */
function hasWidth(className: string | undefined): boolean {
  return className !== undefined && className.split(/\s+/).some((token) => /^(w|basis|flex|grow)-/.test(token) || token === 'flex-1')
}

/** A thin horizontal bar for one magnitude, for use inside table cells. */
export function Meter({ value, max = 1, color = INK[500], height = 4, track = 'bg-slate-100', className, ariaLabel }: MeterProps) {
  const share = max > 0 ? Math.min(1, Math.max(0, value / max)) : 0
  return (
    <div role={ariaLabel ? 'img' : undefined} aria-label={ariaLabel} aria-hidden={ariaLabel ? undefined : true} className={cx(hasWidth(className) ? null : 'w-full', 'overflow-hidden rounded-full', track, className)} style={{ height }}>
      {/* The fill is a full-width bar scaled to the value, so a change of value never moves layout. */}
      <div className="grow-x meter-fill h-full w-full origin-left rounded-full" style={{ transform: `scaleX(${share})`, background: color }} />
    </div>
  )
}

interface ScaleLegendProps {
  label: string
  /** Text under the left end, the middle and the right end. */
  lo: string
  mid?: string
  hi: string
  /** CSS background of the bar. */
  gradient: string
  width?: number
  className?: string
}

/** A gradient bar with end labels. */
export function ScaleLegend({ label, lo, mid, hi, gradient, width = 132, className }: ScaleLegendProps) {
  return (
    <div className={cx('inline-flex items-center gap-2 text-micro text-slate-500', className)}>
      <span>{label}</span>
      <span className="num">{lo}</span>
      <span className="relative h-2 rounded-full ring-1 ring-slate-200" style={{ width, background: gradient }}>
        {mid ? <span className="num absolute top-3 left-1/2 -translate-x-1/2 whitespace-nowrap">{mid}</span> : null}
      </span>
      <span className="num">{hi}</span>
    </div>
  )
}

/** Legend for the explanation-score scale: rose below the median, white at it, emerald above. */
export function ScoreLegend({ median, of = 'the median', className }: { median: number; of?: string; className?: string }) {
  return (
    <div className={cx('inline-flex items-center gap-2 text-micro text-slate-500', className)}>
      <span>Explanation score</span>
      <span>low</span>
      <span aria-hidden className="h-2 w-24 rounded-full ring-1 ring-slate-200" style={{ background: SCORE_SCALE_CSS }} />
      <span>high</span>
      <span className="text-slate-500">
        white at {of}, <span className="num">{fmt(median, 3)}</span>
      </span>
    </div>
  )
}

interface DotIntervalProps {
  value: number
  interval?: readonly [number, number] | null
  domain: readonly [number, number]
  color: string
  width?: number
  height?: number
  ariaLabel: string
}

/** A dot with its interval on a shared horizontal scale, for comparing estimates in a column. */
export function DotInterval({ value, interval, domain, color, width = 120, height = 14, ariaLabel }: DotIntervalProps) {
  const x = scaleLinear().domain([domain[0], domain[1]]).range([4, width - 4]).clamp(true)
  const mid = height / 2
  return (
    <svg width={width} height={height} role="img" aria-label={ariaLabel} className="block">
      <line x1={4} x2={width - 4} y1={mid} y2={mid} stroke={INK[200]} strokeWidth={1} />
      {interval ? <line x1={x(interval[0])} x2={x(interval[1])} y1={mid} y2={mid} stroke={color} strokeWidth={3} strokeLinecap="round" opacity={0.35} /> : null}
      <circle cx={x(value)} cy={mid} r={3} fill={color} />
    </svg>
  )
}
