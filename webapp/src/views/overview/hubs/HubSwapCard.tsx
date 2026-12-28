import { useMemo } from 'react'
import { useBundles } from '../../../data/bundles'
import type { LoopOverview } from '../../../data/types'
import { BundleStatus, Card, CardBody, CardHeader, GuideBar, Skeleton } from '../../../ui'
import { GateBiasNotes } from './GateBiasNotes'
import { HubMatrix, type HubRowGroup } from './HubMatrix'
import { HUB_GROUPS, hubRow } from './hubData'

const NEEDS = ['atlas'] as const

function HubTable({ overview }: { overview: LoopOverview }) {
  const bundles = useBundles(NEEDS)
  const atlas = bundles.data?.atlas
  const groups = useMemo<HubRowGroup[]>(
    () =>
      atlas ? HUB_GROUPS.map((group) => ({ id: group.id, label: group.label, tag: group.tag, tagClassName: group.tagClassName, rows: group.experts.map((expert) => hubRow(atlas, expert)) })) : [],
    [atlas],
  )
  if (bundles.status !== 'ready') return <BundleStatus state={bundles} skeleton={<Skeleton className="h-[440px] w-full" />} />
  return <HubMatrix groups={groups} spotlights={overview.gate_bias_analysis.spotlights} />
}

export function HubSwapCard({ overview }: { overview: LoopOverview }) {
  return (
    <Card labelledBy="hub-title">
      <CardHeader
        id="hub-title"
        title="Emergent universal hubs at loop exit L17"
        subtitle="Layer 17 is the last layer of each loop pass. Activation rate is the share of tokens that pick each expert in the top 8."
      />
      <CardBody className="space-y-4">
        <GuideBar tone="finding" label="Takeaway">
          Even with 0 built-in shared experts, Layer 17 funnels nearly every token through a few universal hubs on Pass 1, swaps in Pass-2-only hubs on Pass 2, and then drops all hubs on Pass 3 so 102 Pass-3 specialists can wake up.
        </GuideBar>
        <div className="grid items-start gap-x-5 gap-y-5 lg:grid-cols-[minmax(0,1fr)_320px]">
          <HubTable overview={overview} />
          <GateBiasNotes architecture={overview.architecture} gateBias={overview.gate_bias_analysis} specialization={overview.pass_specialization} />
        </div>
      </CardBody>
    </Card>
  )
}
