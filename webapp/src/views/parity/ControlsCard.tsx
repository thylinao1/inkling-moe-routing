import { extent, mean } from 'd3-array'
import { useMemo, type ReactNode } from 'react'
import type { ParityControls } from '../../data/types'
import { fmt, fmtInt, fmtP } from '../../lib/format'
import { KeyValue, TintChip } from '../../ui'
import { Band, PanelCard, SubLabel } from './PanelCard'
import { StageJaccardTable } from './StageJaccardTable'
import { VisitProfile } from './VisitProfile'
import { seriesByVisit } from './visitSeries'

const DIGITS = 3

/** The per-visit plot under the two summary values of a control. */
function ByVisit({ readout, plot }: { readout: ReactNode; plot: ReactNode }) {
  return (
    <div className="mt-2 border-t border-slate-100 pt-2.5">
      <div className="mb-1.5 flex min-h-4 items-center justify-between gap-3">
        <SubLabel>By visit</SubLabel>
        <div className="num text-micro text-slate-500">{readout}</div>
      </div>
      {plot}
    </div>
  )
}

function PValue({ value }: { value: number }) {
  return <TintChip tone="neutral">{fmtP(value)}</TintChip>
}

/** Reference comparisons for reading the Jaccard values used in the other views. */
export function ControlsCard({ parity }: { parity: ParityControls }) {
  const polysemy = parity.polysemy_controls
  const effort = parity.part0_smoke_and_closure.effort_none_vs_high_last_token
  const nullRows = parity.null_cross_prompt_baseline_48v
  const nullJaccard = nullRows.map((row) => row.null_jaccard)
  const [nullLo, nullHi] = extent(nullJaccard)
  const nullByVisit = useMemo(() => seriesByVisit(nullRows.map((row) => [row.visit, row.null_jaccard] as const)), [nullRows])
  // The effort comparison is stored as one value per visit, in visit order.
  const effortByVisit = useMemo(() => seriesByVisit(effort.per_visit_jaccard.map((value, visit) => [visit, value] as const)), [effort])
  return (
    <PanelCard
      testId="parity-controls"
      title="Baseline controls"
      subtitle="Reference expert-overlap scores: random token pairs average 0.079, while the same word used in two meanings drops on Pass 3."
    >
      <Band title="Two-meaning word control">
        <p className="text-mini text-slate-500">
          Top-8 expert overlap on the same ambiguous word in two different contexts, across <span className="num">{fmtInt(polysemy.n_pairs)}</span> word pairs.
        </p>
        <StageJaccardTable controls={polysemy} />
        <dl className="divide-y divide-slate-100 border-t border-slate-200">
          <KeyValue label="Wilcoxon p-value, Pass 1 vs. Pass 2">
            <PValue value={polysemy.wilcoxon_p1_vs_p2} />
          </KeyValue>
          <KeyValue label="Wilcoxon p-value, Pass 1 vs. Pass 3">
            <PValue value={polysemy.wilcoxon_p1_vs_p3} />
          </KeyValue>
        </dl>
      </Band>
      <Band title="Random token baseline">
        <p className="text-mini text-slate-500">Top-8 expert overlap between random tokens from different prompts at the same visit.</p>
        <dl className="mt-1 divide-y divide-slate-100">
          <KeyValue label={`Average over ${fmtInt(nullJaccard.length)} visits`}>{fmt(mean(nullJaccard))}</KeyValue>
          <KeyValue label="Range across visits">
            {fmt(nullLo)} to {fmt(nullHi)}
          </KeyValue>
        </dl>
        <VisitProfile
          values={nullByVisit}
          digits={DIGITS}
          subject="Random baseline top-8 expert overlap"
          quantity="random overlap"
          darker="high"
          legend="Darker cells have higher overlap."
        >
          {(readout, plot) => <ByVisit readout={readout} plot={plot} />}
        </VisitProfile>
      </Band>
      <Band title="Thinking effort check">
        <p className="text-mini text-slate-500">
          Routing on the last prompt token of a test prompt with thinking effort set to none versus high, averaged across all 48 visits.
        </p>
        <dl className="mt-1 divide-y divide-slate-100">
          <KeyValue label="Top-8 expert overlap">{fmt(effort.mean_jaccard_48v)}</KeyValue>
          <KeyValue label="Router score cosine">{fmt(effort.mean_logit_cos_48v)}</KeyValue>
        </dl>
        <VisitProfile
          values={effortByVisit}
          digits={DIGITS}
          subject="Top-8 expert overlap between thinking effort settings"
          quantity="expert overlap"
          darker="low"
          legend="Darker cells have lower overlap."
        >
          {(readout, plot) => <ByVisit readout={readout} plot={plot} />}
        </VisitProfile>
      </Band>
    </PanelCard>
  )
}
