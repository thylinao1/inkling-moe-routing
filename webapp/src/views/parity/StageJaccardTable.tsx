import { DotInterval, useMeasure } from '../../charts'
import type { CiStat, PolysemyControls } from '../../data/types'
import { PASS } from '../../lib/colors'
import { fmt, fmtCi } from '../../lib/format'
import { cssVars, staggerDelay } from '../../lib/motion'
import { STAGES } from '../../lib/visits'
import { PassDot, Th } from '../../ui'

/** The shared scale is widened outwards to a multiple of this step. */
const DOMAIN_STEP = 0.05
/** Delay between the intervals of two rows, so the stages are read in model order. */
const ROW_STEP_MS = 60

function sharedDomain(stats: readonly CiStat[]): [number, number] {
  const lo = Math.min(...stats.map((stat) => stat.ci_lo))
  const hi = Math.max(...stats.map((stat) => stat.ci_hi))
  return [Math.floor(lo / DOMAIN_STEP) * DOMAIN_STEP, Math.ceil(hi / DOMAIN_STEP) * DOMAIN_STEP]
}

/** Top-8 Jaccard between the two senses of a word, one row per stage on a shared scale. */
export function StageJaccardTable({ controls }: { controls: PolysemyControls }) {
  const [ref, width] = useMeasure<HTMLDivElement>()
  const stats: Record<(typeof STAGES)[number]['stage'], CiStat> = {
    prelude: controls.prelude_jaccard,
    pass_1: controls.pass1_jaccard,
    pass_2: controls.pass2_jaccard,
    pass_3: controls.pass3_jaccard,
    coda: controls.coda_jaccard,
  }
  const domain = sharedDomain(Object.values(stats))
  return (
    <table className="mt-1 w-full table-fixed border-collapse">
      <thead>
        <tr className="border-b border-slate-200">
          <Th className="w-20 pl-0">Stage</Th>
          <th scope="col" className="px-2 py-2 text-micro font-normal text-slate-500">
            <span className="sr-only">Mean and interval on a shared scale</span>
            <div ref={ref} aria-hidden className="num flex justify-between">
              <span>{fmt(domain[0], 2)}</span>
              <span>{fmt(domain[1], 2)}</span>
            </div>
          </th>
          <Th align="right" className="w-16">
            Mean
          </Th>
          <Th align="right" className="w-32 pr-0">
            95% CI
          </Th>
        </tr>
      </thead>
      <tbody className="divide-y divide-slate-100">
        {STAGES.map(({ stage, label, passNum }, index) => {
          const stat = stats[stage]
          const interval = [stat.ci_lo, stat.ci_hi] as const
          return (
            <tr key={stage} className="tx hover:bg-slate-50">
              <th scope="row" className="py-1.5 text-left text-xs font-normal whitespace-nowrap text-slate-700">
                <span className="inline-flex items-center gap-1.5">
                  <PassDot passNum={passNum} />
                  {label}
                </span>
              </th>
              <td className="px-2">
                {width > 0 ? (
                  <div className="draw-x" style={cssVars({ '--draw-delay': `calc(var(--parity-beat, 0ms) + ${staggerDelay(index, ROW_STEP_MS)}ms)` })}>
                    <DotInterval value={stat.mean} interval={interval} domain={domain} color={PASS[passNum]} width={width} ariaLabel={`${label}: mean ${fmt(stat.mean)}, 95% interval ${fmtCi(interval)}`} />
                  </div>
                ) : null}
              </td>
              <td className="num px-2 text-right text-xs font-semibold text-slate-900">{fmt(stat.mean)}</td>
              <td className="num pl-2 text-right text-xs text-slate-600">{fmtCi(interval)}</td>
            </tr>
          )
        })}
      </tbody>
    </table>
  )
}
