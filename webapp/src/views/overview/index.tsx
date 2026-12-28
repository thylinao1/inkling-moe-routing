import { useMemo, useState } from 'react'
import { useEnumParam, useOptionalIntParam } from '../../app/router'
import { useBundles } from '../../data/bundles'
import type { LoopOverview } from '../../data/types'
import { median } from '../../lib/colors'
import { fmtInt } from '../../lib/format'
import { N_VISITS } from '../../lib/visits'
import { Badge, BundleStatus, Reveal, Section, ViewHeader } from '../../ui'
import { BlockCard } from './block/BlockCard'
import { CoreLayersCard } from './core/CoreLayersCard'
import { HeroCard } from './hero/HeroCard'
import { HubSwapCard } from './hubs/HubSwapCard'
import { LoopPathCard } from './loop/LoopPathCard'
import { isInScope, METRIC_IDS, SCOPES, type MetricId, type Scope } from './metrics'
import './overview.css'
import { SummaryStrip } from './summary/SummaryStrip'

const NEEDS = ['overview'] as const

interface RouteSectionsProps {
  overview: LoopOverview
  metric: MetricId
  onMetric: (metric: MetricId) => void
  scope: Scope
  onScope: (scope: Scope) => void
  pinned: number | null
  onPin: (visit: number | null) => void
}

/**
 * The looped path and the 48-visit chart. They show the same visits, so the visit under the pointer
 * is kept here and marked in both. The rest of the view does not render again while it changes.
 */
function RouteSections({ overview, metric, onMetric, scope, onScope, pinned, onPin }: RouteSectionsProps) {
  const [hovered, setHovered] = useState<number | null>(null)
  const scores = useMemo(() => overview.visits_48.map((visit) => visit.s3_pos_jev_mean), [overview])
  const scoreMedian = useMemo(() => median(scores), [scores])
  const isEnabled = (visit: number): boolean => isInScope(visit, scope)
  const toggle = (visit: number): void => {
    if (isEnabled(visit)) onPin(visit === pinned ? null : visit)
  }
  return (
    <>
      <Section id="path" label="Looped path" order={1} testId="loop-path">
        <LoopPathCard
          architecture={overview.architecture}
          scores={scores}
          scoreMedian={scoreMedian}
          isEnabled={isEnabled}
          pinned={pinned}
          hovered={hovered}
          onHover={setHovered}
          onToggle={toggle}
        />
      </Section>
      <Section id="visits" label="48 visits" order={2}>
        <HeroCard
          overview={overview}
          metric={metric}
          onMetric={onMetric}
          scope={scope}
          onScope={onScope}
          scores={scores}
          scoreMedian={scoreMedian}
          pinned={pinned}
          onPin={onPin}
          hovered={hovered}
          onHover={setHovered}
          onToggle={toggle}
        />
      </Section>
    </>
  )
}

function OverviewContent({ overview }: { overview: LoopOverview }) {
  const [metric, setMetric] = useEnumParam('metric', METRIC_IDS, 'entropy')
  const [scope, setScope] = useEnumParam('scope', SCOPES, 'all48')
  const [pinned, setPinned] = useOptionalIntParam('visit', 0, N_VISITS - 1)
  const { corpus } = overview
  const prompts = fmtInt(corpus.n_prompts)
  const tokens = fmtInt(corpus.total_tokens)
  return (
    <div className="space-y-5">
      <ViewHeader
        id="overview-title"
        title="Overview & Block Sawtooth"
        subtitle={`How Inkling 2 Mini picks 8 of 128 experts for each token across its 3-pass loop, measured on ${prompts} prompts (${tokens} tokens) and matched with Neuronpedia's 7.08M neuron explanation scores.`}
        meta={
          <>
            <Badge mono>{prompts} prompts</Badge>
            <Badge mono>{tokens} tokens</Badge>
            <Badge mono>{fmtInt(corpus.strata.length)} topics</Badge>
          </>
        }
      />
      <div
        aria-label="Quick guide to Inkling 2 Mini routing"
        className="grid gap-3 rounded-xl border border-slate-200 bg-white px-5 py-3.5 text-xs leading-relaxed text-slate-600 shadow-panel md:grid-cols-3 md:gap-6"
      >
        <div>
          <p className="font-semibold text-slate-900">1. One looped model, 48 visits</p>
          <p className="mt-0.5">
            Inkling 2 Mini has <span className="num text-slate-800">24</span> physical layers, but runs its <span className="num text-slate-800">12</span> middle layers{' '}
            <span className="num text-slate-800">3</span> times in a loop with the same weights, creating <span className="num text-slate-800">48</span> total steps (called visits).
          </p>
        </div>
        <div>
          <p className="font-semibold text-slate-900">2. Routing picks 8 of 128 experts</p>
          <p className="mt-0.5">
            At every visit, a router selects <span className="num text-slate-800">8</span> experts per token, with <span className="num text-slate-800">0</span> built-in shared experts. Neuronpedia explains individual neurons inside experts, not which experts the router chose.
          </p>
        </div>
        <div>
          <p className="font-semibold text-slate-900">3. How to explore this study</p>
          <p className="mt-0.5">
            Read the <span className="num text-slate-800">4</span> headline findings below, then inspect single words in{' '}
            <strong className="font-medium text-slate-800">Token Routing</strong>, browse all <span className="num text-slate-800">128</span> experts in{' '}
            <strong className="font-medium text-slate-800">Expert Atlas</strong>, or test safety masks in <strong className="font-medium text-slate-800">Refusal Diffs</strong>.
          </p>
        </div>
      </div>
      <Section id="summary" label="Summary">
        <SummaryStrip overview={overview} />
      </Section>
      <RouteSections overview={overview} metric={metric} onMetric={setMetric} scope={scope} onScope={setScope} pinned={pinned} onPin={setPinned} />
      <Section id="blocks" label="Blocks and layers" still className="grid gap-5 lg:grid-cols-12">
        <Reveal testId="block-sawtooth" className="lg:col-span-5">
          <BlockCard overview={overview} metric={metric} scope={scope} pinned={pinned} />
        </Reveal>
        <Reveal testId="core-layers" order={1} className="lg:col-span-7">
          <CoreLayersCard overview={overview} pinned={pinned} />
        </Reveal>
      </Section>
      <Section id="hubs" label="Hub swap" testId="hub-swap">
        <HubSwapCard overview={overview} />
      </Section>
    </div>
  )
}

export default function OverviewView() {
  const bundles = useBundles(NEEDS)
  if (bundles.status !== 'ready') return <BundleStatus state={bundles} />
  return <OverviewContent overview={bundles.data.overview} />
}
