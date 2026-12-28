import type { ParitySensitivity } from '../../data/types'
import { fmt, humanize } from '../../lib/format'
import { Th, TintChip } from '../../ui'
import { Band } from './PanelCard'

const METRIC_LABELS: Record<string, string> = {
  p12_jacc: 'Top-8 Jaccard, P1 → P2',
  p23_jacc: 'Top-8 Jaccard, P2 → P3',
  p12_cos: 'Logit cosine, P1 → P2',
  p23_cos: 'Logit cosine, P2 → P3',
}

const DIGITS = 4
const SMALLEST_SHOWN = 10 ** -DIGITS

/** Four decimals. A non-zero difference that would round to zero is shown as a bound instead. */
function fmtDifference(value: number | undefined): string {
  if (value !== undefined && value > 0 && value < SMALLEST_SHOWN / 2) return `<${fmt(SMALLEST_SHOWN, DIGITS)}`
  return fmt(value, DIGITS)
}

interface SensitivityTableProps {
  rows: Record<string, Partial<ParitySensitivity>>
  runLabels: readonly [string, string]
}

const CELL = 'num px-2 py-1.5 text-right text-xs text-slate-700'

/** How much the pass-to-pass metrics move between the two runs. */
export function SensitivityTable({ rows, runLabels }: SensitivityTableProps) {
  return (
    <Band title="Loop metrics in the two runs">
      <table className="-my-1.5 w-full border-collapse">
        <thead>
          <tr className="border-b border-slate-200">
            <Th className="pl-0">Metric</Th>
            <Th align="right">{runLabels[0]}</Th>
            <Th align="right">{runLabels[1]}</Th>
            <Th align="right" title="Absolute difference between the two means">
              Difference
            </Th>
            <Th align="right" className="pr-0" title="Largest absolute difference for a single prompt">
              Max per prompt
            </Th>
          </tr>
        </thead>
        <tbody className="divide-y divide-slate-100">
          {Object.entries(rows).map(([key, row]) => (
            <tr key={key} className="tx hover:bg-slate-50">
              <th scope="row" className="py-1.5 pr-2 text-left text-xs font-normal text-slate-600">
                {METRIC_LABELS[key] ?? humanize(key)}
              </th>
              <td className={CELL}>{fmt(row.vllm_mean, DIGITS)}</td>
              <td className={CELL}>{fmt(row.eager_mean, DIGITS)}</td>
              <td className={CELL}>
                <TintChip tone="neutral">{fmtDifference(row.abs_diff)}</TintChip>
              </td>
              <td className={`${CELL} pr-0`}>{fmtDifference(row.max_prompt_abs_diff)}</td>
            </tr>
          ))}
        </tbody>
      </table>
    </Band>
  )
}
