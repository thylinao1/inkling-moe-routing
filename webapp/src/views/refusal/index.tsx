import { useEnumParam, useOptionalIntParam } from '../../app/router'
import { useBundles } from '../../data/bundles'
import type { Part2Analysis } from '../../data/types'
import { fmtInt } from '../../lib/format'
import { N_VISITS } from '../../lib/visits'
import { Badge, BundleStatus, GuideBar, Section, ViewHeader } from '../../ui'
import { CausalCard } from './causal/CausalCard'
import { EFFECT_FILTERS, LOCI, LOCUS_PARAMS } from './constants'
import { DiffCard } from './diff/DiffCard'
import { ExpertTable } from './ExpertTable'
import { LocusCard } from './LocusCard'
import { ProbeCard } from './ProbeCard'
import { SpotlightCard } from './SpotlightCard'
import './refusal.css'

const NEEDS = ['refusal'] as const

export default function RefusalView() {
  const bundles = useBundles(NEEDS)
  const [locusParam, setLocusParam] = useEnumParam('locus', LOCUS_PARAMS, 'a')
  const [pinned, setPinned] = useOptionalIntParam('rvisit', 0, N_VISITS - 1)
  const [filter, setFilter] = useEnumParam('efilter', EFFECT_FILTERS, 'all')
  if (bundles.status !== 'ready') return <BundleStatus state={bundles} />
  const { part2_analysis: analysis, causal_verification: causal } = bundles.data.refusal
  const locus = analysis[LOCI[locusParam].key]
  return (
    <div className="space-y-5">
      <ViewHeader
        id="refusal-title"
        title="Refusal Diffs & Causal Masking"
        subtitle="Tests whether topic-matched harmful and benign prompts trigger different experts before the reply starts, and whether blocking those experts actually breaks refusal."
        meta={<HeaderCounts analysis={analysis} />}
      />
      <GuideBar tone="finding" label="Headline result">
        Linear probes separate harmful from benign prompts near-perfectly from both layer inputs (0.996 AUROC) and router scores (0.993 AUROC), led by{' '}
        <span className="num text-slate-900">L11 E53</span> on all three passes. Yet blocking the top 16 active refusal experts causes{' '}
        <strong className="font-semibold text-slate-900">0/24 compliance flips</strong>: the model still refuses every prompt, and only its default &ldquo;I can&apos;t help&rdquo; opening phrase disappears (0/23 vs. 45/71 under random masks).
      </GuideBar>
      <Section id="locus" label="Comparison point">
        <LocusCard loci={analysis} value={locusParam} onChange={setLocusParam} />
      </Section>
      <Section id="probes" label="Probes" order={1}>
        <ProbeCard locus={locus} locusKey={locusParam} pinned={pinned} onPin={setPinned} />
      </Section>
      <Section id="spotlight" label="Spotlight expert">
        <SpotlightCard locus={locus} locusKey={locusParam} />
      </Section>
      <Section id="expert-visits" label="Expert-visits">
        <ExpertTable locus={locus} filter={filter} onFilter={setFilter} pinned={pinned} />
      </Section>
      <Section id="causal-masking" label="Causal masking">
        <CausalCard causal={causal} />
      </Section>
      <Section id="responses" label="Raw responses">
        <DiffCard causal={causal} />
      </Section>
    </div>
  )
}

function HeaderCounts({ analysis }: { analysis: Part2Analysis }) {
  const counts = [
    { value: analysis.n_total_prompts, label: 'prompts' },
    { value: analysis.n_all_hb_pairs, label: 'harmful and benign pairs' },
    { value: analysis.n_verified_refused_complied_pairs, label: 'verified refused and complied pairs' },
  ]
  return counts.map((count) => (
    <Badge key={count.label}>
      <span className="num">{fmtInt(count.value)}</span> {count.label}
    </Badge>
  ))
}
