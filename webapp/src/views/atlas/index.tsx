import { useMemo } from 'react'
import { useBundles } from '../../data/bundles'
import type { ExpertAtlas, LoopOverview } from '../../data/types'
import { median } from '../../lib/colors'
import { fmtInt } from '../../lib/format'
import { Badge, BundleStatus, cx, EmptyNote, Reveal, Section, ViewHeader } from '../../ui'
import { AnchorCard } from './AnchorCard'
import { ExpertTableCard } from './ExpertTableCard'
import { toRows } from './model'
import { MoeSlot } from './MoeSlot'
import { useAtlasState } from './state'
import './atlas.css'

const NEEDS = ['atlas', 'overview'] as const
/** A column of the experts section, held 16px under the fixed bar. */
const COLUMN = 'min-w-0 lg:sticky lg:top-[calc(var(--shell-top)+16px)]'

function AtlasContent({ atlas, overview }: { atlas: ExpertAtlas; overview: LoopOverview }) {
  const anchors = useMemo(() => new Set(atlas.anchor_visits), [atlas])
  const state = useAtlasState(anchors)
  const { visit, expert } = state
  const record = Object.hasOwn(atlas.visits, String(visit)) ? atlas.visits[String(visit)] : undefined
  const rows = useMemo(() => (record ? toRows(record) : []), [record])
  const medianScore = useMemo(
    () => median(rows.flatMap((entry) => (entry.data.pos_jev_mean === null ? [] : [entry.data.pos_jev_mean]))),
    [rows],
  )
  const row = rows.find((entry) => entry.id === expert)
  const arch = overview.architecture
  const subtitle = `Browse all ${fmtInt(arch.n_experts)} experts across ${fmtInt(anchors.size)} checkpoints of the 48-step loop (called visits). Check whether the 1,152 neurons inside each expert share one theme, and preview a drop-in Mixture-of-Experts panel for Neuronpedia.`

  return (
    <div className="space-y-5">
      <ViewHeader
        id="atlas-title"
        title="Expert Atlas & Neuronpedia MoE Slot"
        subtitle={subtitle}
        meta={<Badge mono>{fmtInt(overview.corpus.total_tokens)} corpus tokens</Badge>}
      />
      {record && row ? (
        <>
          <Section id="anchors" label="Anchor visits">
            <AnchorCard atlas={atlas} overview={overview} anchors={anchors} visit={visit} record={record} onSelect={state.setVisit} />
          </Section>
          <Section id="experts" label="Experts" still className="grid grid-cols-1 items-start gap-4 lg:grid-cols-12">
            {/* Both columns stick, so the shorter one stays in view beside the taller one. */}
            <Reveal className={cx(COLUMN, 'lg:col-span-7')}>
              <ExpertTableCard rows={rows} medianScore={medianScore} state={state} />
            </Reveal>
            <Reveal order={1} className={cx(COLUMN, 'lg:col-span-5')}>
              <MoeSlot
                atlas={atlas}
                overview={overview}
                anchors={anchors}
                visit={visit}
                record={record}
                rows={rows}
                row={row}
                medianScore={medianScore}
                onVisit={state.setVisit}
                onExpert={state.setExpert}
              />
            </Reveal>
          </Section>
        </>
      ) : (
        <EmptyNote>No record for this visit and expert.</EmptyNote>
      )}
    </div>
  )
}

export default function AtlasView() {
  const bundles = useBundles(NEEDS)
  if (bundles.status !== 'ready') return <BundleStatus state={bundles} />
  return <AtlasContent atlas={bundles.data.atlas} overview={bundles.data.overview} />
}
