import type { ParityReport } from '../../data/types'
import { MISSING } from '../../lib/format'
import { Badge } from '../../ui'
import { PanelBody, PanelCard } from './PanelCard'
import { ParityBlock } from './ParityBlock'

const BF16_RUN_LABELS = ['NVFP4', 'Eager bf16'] as const

/** "NVIDIA H100 NVL" gives "H100 NVL", to fit a table column. */
function shortGpuName(name: string | undefined): string {
  return name?.replace(/^NVIDIA\s+/, '') ?? MISSING
}

export function GpuParityCard({ report }: { report: Partial<ParityReport> }) {
  return (
    <PanelCard
      testId="parity-h100-l4"
      title="Cross-GPU check: H100 vs. L4"
      subtitle="Sanity check comparing routing on the same 20 prompts across NVIDIA H100 NVL and L4 GPUs using the 4-bit (NVFP4) checkpoint."
    >
      <ParityBlock report={report} runLabels={[shortGpuName(report.vllm_gpu), shortGpuName(report.eager_gpu)]} />
    </PanelCard>
  )
}

/** Queued while the bundle field is null, and the full comparison once it holds a report. */
export function Bf16ParityCard({ report }: { report: Partial<ParityReport> | null }) {
  if (report === null) {
    return (
      <PanelCard testId="parity-bf16" state="queued" title="4-bit vs. full-precision (bf16) check">
        <PanelBody>
          <Badge tone="queued">Full-precision bf16 check: queued</Badge>
          <p className="mt-2 text-xs text-slate-500">This comparison has not been run yet.</p>
        </PanelBody>
      </PanelCard>
    )
  }
  return (
    <PanelCard testId="parity-bf16" state="ready" title="4-bit vs. full-precision (bf16) check" subtitle="Routing on the same prompts in the 4-bit (NVFP4) checkpoint versus full-precision bf16.">
      <ParityBlock report={report} runLabels={BF16_RUN_LABELS} />
    </PanelCard>
  )
}
