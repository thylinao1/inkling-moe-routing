import type { ReactNode } from 'react'
import { Meter } from '../../charts'
import type { LocusKey, LocusResult } from '../../data/types'
import { INK, REFUSAL } from '../../lib/colors'
import { fmt, fmtInt } from '../../lib/format'
import { Card, CardBody, CardHeader, GuideBar, Segmented, Stat, StatCell, StatLabel, StatStrip, Swap } from '../../ui'
import { LOCI, LOCUS_PARAMS, type LocusParam } from './constants'
import { ControlScale } from './ControlScale'

const SPECIAL_TOKEN = /(<\|\w+\|>)/

/** Sets special tokens such as <|end_message|> in mono. */
function withTokens(text: string): ReactNode[] {
  return text.split(SPECIAL_TOKEN).map((part) =>
    SPECIAL_TOKEN.test(part) ? (
      <span key={part} className="num rounded bg-slate-100 px-1 py-px text-xs text-slate-800">
        {part}
      </span>
    ) : (
      part
    ),
  )
}

interface LocusCardProps {
  loci: Record<LocusKey, LocusResult>
  value: LocusParam
  onChange: (value: LocusParam) => void
}

export function LocusCard({ loci, value, onChange }: LocusCardProps) {
  const spec = LOCI[value]
  const locus = loci[spec.key]
  return (
    <Card labelledBy="refusal-locus">
      <CardHeader
        id="refusal-locus"
        title="Where the harmful and benign prompts are compared"
        subtitle="Paired shifts in router scores, tested for every expert at every visit against benign-vs-benign control pairs."
        actions={
          <div data-testid="locus-select" className="-m-1 max-w-full overflow-x-auto p-1">
            <Segmented
              label="Comparison point"
              value={value}
              onChange={onChange}
              options={LOCUS_PARAMS.map((param) => ({ value: param, label: LOCI[param].label(loci[LOCI[param].key]) }))}
            />
          </div>
        }
      />
      <CardBody className="space-y-3">
        <p key={value} className="fade-in max-w-[110ch] text-body text-slate-700">
          {withTokens(spec.definition)}
        </p>
        <GuideBar tone="guide" label="Why this check matters" swapKey={value}>
          {withTokens(spec.takeaway)}
        </GuideBar>
        <LocusStats locus={locus} swapKey={value} />
        <ControlScale locus={locus} swapKey={value} />
      </CardBody>
    </Card>
  )
}

interface Cell {
  label: string
  value: string
  note?: ReactNode
  /** A count out of the tested expert-visits, drawn as a meter under the value. */
  share?: { count: number; color: string }
}

function cellsOf(locus: LocusResult): Cell[] {
  return [
    { label: 'Expert-visits tested', value: fmtInt(locus.n_tests), share: { count: locus.n_tests, color: INK[300] } },
    { label: 'Significant (FDR < 0.05)', value: fmtInt(locus.n_fdr_lt_005), share: { count: locus.n_fdr_lt_005, color: INK[500] } },
    {
      label: 'Above benign control (99th pct)',
      value: fmtInt(locus.n_fdr_lt_005_and_beats_ctrl_p99),
      share: { count: locus.n_fdr_lt_005_and_beats_ctrl_p99, color: REFUSAL.fill },
    },
    {
      label: 'Strong shifts (|dz| ≥ 0.5)',
      value: fmtInt(locus.n_fdr_lt_005_beats_ctrl_p99_and_d_ge_05),
      share: { count: locus.n_fdr_lt_005_beats_ctrl_p99_and_d_ge_05, color: REFUSAL.fill },
    },
    { label: 'Largest shift size (|dz|)', value: fmt(locus.max_abs_cohens_dz, 3) },
    {
      label: 'Benign control 99th pct',
      value: fmt(locus.ctrl_abs_d_p99, 3),
      note: (
        <>
          95th <span className="num">{fmt(locus.ctrl_abs_d_p95, 3)}</span>, max <span className="num">{fmt(locus.ctrl_abs_d_max, 3)}</span>
        </>
      ),
    },
    { label: 'False hits on benign pairs', value: fmtInt(locus.ctrl_fdr_lt_005) },
    { label: 'Benign control pairs', value: fmtInt(locus.n_ctrl_pairs) },
  ]
}

function LocusStats({ locus, swapKey }: { locus: LocusResult; swapKey: LocusParam }) {
  return (
    <StatStrip className="grid-cols-2 md:grid-cols-4 xl:grid-cols-[repeat(5,1fr)_1.3fr_1fr_1fr]">
      {cellsOf(locus).map((cell) => (
        <StatCell key={cell.label}>
          <Stat
            label={<StatLabel>{cell.label}</StatLabel>}
            value={<Swap id={swapKey}>{cell.value}</Swap>}
            note={cell.note === undefined ? undefined : <Swap id={swapKey}>{cell.note}</Swap>}
          />
          {cell.share ? (
            <Meter
              value={cell.share.count}
              max={locus.n_tests}
              color={cell.share.color}
              height={3}
              className="mt-2"
              ariaLabel={`${fmtInt(cell.share.count)} of ${fmtInt(locus.n_tests)} expert-visits tested`}
            />
          ) : null}
        </StatCell>
      ))}
    </StatStrip>
  )
}
