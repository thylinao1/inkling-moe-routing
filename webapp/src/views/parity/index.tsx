import { useBundles } from '../../data/bundles'
import { BundleStatus, Skeleton } from '../../ui'
import { Arrive } from './Arrive'
import { CaveatsCard } from './CaveatsCard'
import { ClosureCard } from './ClosureCard'
import { ControlsCard } from './ControlsCard'
import { Bf16ParityCard, GpuParityCard } from './ParityCards'
import './parity.css'

const NEEDS = ['parity'] as const

function PanelSkeleton() {
  return (
    <div role="status" aria-label="Loading data" className="space-y-3">
      <Skeleton className="h-72 w-full bg-white ring-1 ring-slate-200" />
      <Skeleton className="h-96 w-full bg-white ring-1 ring-slate-200" />
    </div>
  )
}

/** Content of the "Parity & Caveats" drawer: numerical checks, controls and the limits of the study. */
export default function ParityPanel() {
  const bundles = useBundles(NEEDS)
  if (bundles.status !== 'ready') return <BundleStatus state={bundles} skeleton={<PanelSkeleton />} />
  const { parity } = bundles.data
  const blocks = [
    { key: 'closure', node: <ClosureCard smoke={parity.part0_smoke_and_closure} /> },
    { key: 'gpu', node: <GpuParityCard report={parity.nvfp4_h100_vs_l4_parity} /> },
    { key: 'bf16', node: <Bf16ParityCard report={parity.nvfp4_vs_eager_bf16_parity} /> },
    { key: 'controls', node: <ControlsCard parity={parity} /> },
    { key: 'caveats', node: <CaveatsCard parity={parity} /> },
  ]
  return (
    <div className="space-y-3">
      {blocks.map((block, order) => (
        <Arrive key={block.key} order={order}>
          {block.node}
        </Arrive>
      ))}
    </div>
  )
}
