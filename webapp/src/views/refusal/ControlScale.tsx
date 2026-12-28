import type { LocusResult } from '../../data/types'
import { INK, REFUSAL } from '../../lib/colors'
import { fmt } from '../../lib/format'
import { LegendItem, Panel, Swap } from '../../ui'
import type { LocusParam } from './constants'

/**
 * One axis of absolute effect size: the range of the benign control pairs, and where the largest
 * harmful against benign effect of the locus falls on it.
 */
export function ControlScale({ locus, swapKey }: { locus: LocusResult; swapKey: LocusParam }) {
  const { max_abs_cohens_dz: largest, ctrl_abs_d_p95: p95, ctrl_abs_d_p99: p99, ctrl_abs_d_max: controlMax } = locus
  const end = Math.max(largest, controlMax)
  const at = (value: number): string => `${end > 0 ? (value / end) * 100 : 0}%`
  return (
    <Panel
      tone="inset"
      label="Effect sizes against benign control pairs"
      help="Absolute paired effect size |dz|. The darker range runs from zero to the 99th percentile of the tests on benign versus benign control pairs."
    >
      <div className="flex items-center gap-3">
        <span className="num text-micro text-slate-500">0</span>
        <svg
          width="100%"
          height={22}
          role="img"
          aria-label={`Control 99th percentile ${fmt(p99, 3)}, control maximum ${fmt(controlMax, 3)}, largest effect size ${fmt(largest, 3)}`}
          className="block min-w-0 flex-1 overflow-visible"
        >
          <g className="draw-x">
            <rect x="0" y={9} width="100%" height={4} rx={2} fill={INK[200]} />
            <rect x="0" y={9} width={at(p99)} height={4} rx={2} fill={INK[400]} />
            <line x1={at(p95)} x2={at(p95)} y1={6} y2={16} stroke={INK[500]} strokeWidth={1.5} />
            <line x1={at(p99)} x2={at(p99)} y1={3} y2={19} stroke={INK[700]} strokeWidth={1.5} />
            <line x1={at(controlMax)} x2={at(controlMax)} y1={3} y2={19} stroke={INK[700]} strokeWidth={1.5} strokeDasharray="3 2" />
            <circle cx={at(largest)} cy={11} r={5} fill={REFUSAL.fill} stroke="#ffffff" strokeWidth={2} className="chart-morph" />
          </g>
        </svg>
        <span className="num text-micro text-slate-500">
          <Swap id={swapKey}>{fmt(end, 3)}</Swap>
        </span>
      </div>
      <div className="mt-1.5 flex flex-wrap justify-center gap-x-5 gap-y-1">
        <LegendItem color={INK[500]} shape="line">
          Benign control 95th pct <span className="num text-slate-800">{fmt(p95, 3)}</span>
        </LegendItem>
        <LegendItem color={INK[700]} shape="line">
          99th pct <span className="num text-slate-800">{fmt(p99, 3)}</span>
        </LegendItem>
        <LegendItem color={INK[700]} shape="dash">
          Control max <span className="num text-slate-800">{fmt(controlMax, 3)}</span>
        </LegendItem>
        <LegendItem color={REFUSAL.fill}>
          Largest shift (harmful vs. benign) <span className="num text-slate-800">{fmt(largest, 3)}</span>
        </LegendItem>
      </div>
    </Panel>
  )
}
