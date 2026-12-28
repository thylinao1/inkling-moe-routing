import { fmt, fmtInt } from '../../lib/format'
import { normalize } from '../../lib/colors'
import { lastInputWasKeyboard } from '../../lib/motion'
import { HEAT_LABEL, heatGradient, type HeatDomain, type HeatKey } from './heat'
import { Swapped } from './motion'

const BAR_WIDTH = 112

interface HeatScaleProps {
  heat: HeatKey
  domain: HeatDomain | null
  /** The selected token and its value in the chosen measure. */
  token: number
  value: number | null
}

/** Colour scale of the ribbon, with the place of the selected token marked on it. */
export function HeatScale({ heat, domain, token, value }: HeatScaleProps) {
  const lo = fmt(domain?.lo)
  const hi = fmt(domain?.hi)
  const offset = value === null || !domain ? null : normalize(value, domain.lo, domain.hi) * BAR_WIDTH
  return (
    <div data-instant={lastInputWasKeyboard()} className="flex flex-wrap items-center gap-x-4 gap-y-1 text-micro text-slate-500">
      <div className="inline-flex items-center gap-2">
        <span>{HEAT_LABEL[heat]}</span>
        <Swapped id={lo} className="num inline-block">
          {lo}
        </Swapped>
        <span aria-hidden className="relative h-2 rounded-full ring-1 ring-slate-200" style={{ width: BAR_WIDTH, background: heatGradient(heat) }}>
          {offset === null ? null : (
            <span className="tok-scale-mark absolute -top-1 -left-px h-4 w-0.5 rounded-full bg-slate-900" style={{ transform: `translateX(${offset}px)` }} />
          )}
        </span>
        <Swapped id={hi} className="num inline-block">
          {hi}
        </Swapped>
      </div>
      <span className="inline-flex items-center gap-1.5 border-l border-slate-200 pl-4 whitespace-nowrap">
        Token <span className="num text-slate-700">{fmtInt(token)}</span>
        <Swapped id={`${token}:${fmt(value)}`} className="num inline-block text-mini font-semibold text-slate-900">
          {fmt(value)}
        </Swapped>
      </span>
    </div>
  )
}
