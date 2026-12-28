import { PASS, PASS_TEXT } from '../../lib/colors'
import { fmtPct } from '../../lib/format'
import { Swap } from '../../ui'

type Shares = readonly [number, number, number]

interface PassSplitProps {
  shares: Shares
  selection: string
}

const PASS_NUMBERS = [1, 2, 3] as const

/**
 * The split of an expert's activations over the three passes. Every segment is a full-width bar
 * that is scaled and shifted, so a new split moves by transform only.
 */
export function PassSplit({ shares, selection }: PassSplitProps) {
  const total = shares[0] + shares[1] + shares[2]
  const parts = shares.map((share) => (total > 0 ? share / total : 0))
  const starts = parts.map((_, index) => parts.slice(0, index).reduce((sum, part) => sum + part, 0))
  const label = `Pass 1 ${fmtPct(shares[0], 0)}, pass 2 ${fmtPct(shares[1], 0)}, pass 3 ${fmtPct(shares[2], 0)}`
  return (
    <div>
      <div role="img" aria-label={label} title={label} className="wipe-x relative h-2 w-full overflow-hidden rounded-full bg-slate-100">
        {PASS_NUMBERS.map((pass, index) => (
          <span key={pass} className="atlas-bar absolute inset-0 origin-left" style={{ transform: `translateX(${starts[index] * 100}%) scaleX(${parts[index]})`, background: PASS[pass] }} />
        ))}
        {starts.slice(1).map((start, index) => (
          <span key={index} className="atlas-bar absolute inset-0" style={{ transform: `translateX(${start * 100}%)` }}>
            <span className="absolute inset-y-0 left-0 w-px bg-white" />
          </span>
        ))}
      </div>
      <div className="num mt-1 flex justify-between text-micro">
        {PASS_NUMBERS.map((pass, index) => (
          <span key={pass} style={{ color: PASS_TEXT[pass] }}>
            <Swap id={selection}>
              P{pass} {fmtPct(shares[index], 0)}
            </Swap>
          </span>
        ))}
      </div>
    </div>
  )
}
