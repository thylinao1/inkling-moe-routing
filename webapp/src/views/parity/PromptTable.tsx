import type { ParityReport } from '../../data/types'
import { fmt, fmtInt, MISSING } from '../../lib/format'
import { Disclosure, Th } from '../../ui'
import { PaneFoot } from './PanelCard'

const COSINE_DIGITS = 6
const JACCARD_DIGITS = 4
const CELL = 'num px-2 py-1 text-right text-xs text-slate-700'

/** Agreement of the two runs for each prompt, closed until asked for. */
export function PromptTable({ rows }: { rows: readonly Partial<ParityReport['per_prompt'][number]>[] }) {
  return (
    <PaneFoot>
      <Disclosure summary="Agreement by prompt">
        <table className="w-full border-collapse">
          <thead>
            <tr className="border-b border-slate-200">
              <Th className="pl-0">Prompt</Th>
              <Th align="right">Tokens</Th>
              <Th align="right">Logit cosine</Th>
              <Th align="right" className="pr-0">
                Top-8 Jaccard
              </Th>
            </tr>
          </thead>
          <tbody className="divide-y divide-slate-100">
            {rows.map((row, index) => (
              <tr key={row.id ?? index} className="tx hover:bg-slate-50">
                <th scope="row" className="num py-1 pr-2 text-left text-xs font-normal break-all text-slate-600">
                  {row.id ?? MISSING}
                </th>
                <td className={CELL}>{fmtInt(row.n_tokens)}</td>
                <td className={CELL}>{fmt(row.mean_48v_rl_cos, COSINE_DIGITS)}</td>
                <td className={`${CELL} pr-0`}>{fmt(row.mean_48v_top8_jaccard, JACCARD_DIGITS)}</td>
              </tr>
            ))}
          </tbody>
        </table>
      </Disclosure>
    </PaneFoot>
  )
}
