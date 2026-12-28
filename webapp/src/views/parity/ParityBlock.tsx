import type { ParityReport } from '../../data/types'
import { fmt, fmtInt, fmtSci, MISSING } from '../../lib/format'
import { Stat, StatCell, StatStrip } from '../../ui'
import { OverlapStrip } from './OverlapStrip'
import { PanelBody } from './PanelCard'
import { PromptTable } from './PromptTable'
import { SensitivityTable } from './SensitivityTable'

interface ParityBlockProps {
  /** Any field may be missing: numbers print n/a, and a missing array hides its chart. */
  report: Partial<ParityReport>
  /** Column names for the two runs. */
  runLabels: readonly [string, string]
}

function OverallStrip({ overall }: { overall: Partial<ParityReport['overall']> }) {
  return (
    <StatStrip className="mt-2.5 grid-cols-2 sm:grid-cols-4">
      <StatCell className="col-span-2">
        <Stat size="lg" label="Router logit cosine" value={fmt(overall.mean_48v_rl_cos, 6)} note="mean of 48 visits" />
      </StatCell>
      <StatCell>
        <Stat label="Lowest cosine" value={fmt(overall.min_visit_rl_cos, 6)} note="among visit means" />
      </StatCell>
      <StatCell>
        <Stat label="Top-8 Jaccard" value={fmt(overall.mean_48v_top8_jaccard, 4)} note="mean of visits" />
      </StatCell>
      <StatCell>
        <Stat label="Top-8 overlap" value={fmt(overall.mean_48v_top8_overlap, 4)} note="mean of visits" />
      </StatCell>
      <StatCell>
        <Stat label="Top-1 match" value={fmt(overall.mean_48v_top1_match, 4)} note="mean of visits" />
      </StatCell>
      <StatCell>
        <Stat label="JS divergence" value={fmtSci(overall.mean_48v_jsd_sig)} note="nats" />
      </StatCell>
      <StatCell>
        <Stat label="Entropy difference" value={fmtSci(overall.mean_48v_abs_entropy_diff)} note="absolute, nats" />
      </StatCell>
    </StatStrip>
  )
}

/** One parity comparison: agreement over all visits, per visit, per prompt, and the effect on the loop metrics. */
export function ParityBlock({ report, runLabels }: ParityBlockProps) {
  const sensitivity = report.headline_loop_metric_sensitivity
  const perPrompt = report.per_prompt
  return (
    <>
      <PanelBody>
        <p className="text-xs text-slate-600">
          <span className="num text-slate-800">{fmtInt(report.n_prompts)}</span> prompts,{' '}
          <span className="num text-slate-800">{fmtInt(report.total_tokens)}</span> tokens, {report.vllm_gpu ?? MISSING} and {report.eager_gpu ?? MISSING}
        </p>
        <OverallStrip overall={report.overall ?? {}} />
      </PanelBody>
      {report.per_visit ? <OverlapStrip perVisit={report.per_visit} /> : null}
      {sensitivity ? <SensitivityTable rows={sensitivity} runLabels={runLabels} /> : null}
      {perPrompt && perPrompt.length > 0 ? <PromptTable rows={perPrompt} /> : null}
    </>
  )
}
