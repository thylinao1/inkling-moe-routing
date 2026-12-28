import { Meter } from '../../charts'
import type { AtlasExpert, RefusalExpert } from '../../data/types'
import { INK, PASS, REFUSAL } from '../../lib/colors'
import { domainLabel, expertTag, fmt, fmtP, fmtPct, fmtPp, fmtSigned } from '../../lib/format'
import { cssVars } from '../../lib/motion'
import { visitInfo } from '../../lib/visits'
import { Badge, CoordTag, KeyValue, Skeleton, Swap } from '../../ui'
import { AtlasLink } from './AtlasLink'
import { SPOTLIGHT, type LocusParam } from './constants'
import { Explanations } from './Explanations'

/** The selection-rate meters grow one pass after the other. */
const METER_START_MS = 120
const METER_COLUMN_STEP_MS = 120

const SUB_LABEL = 'text-mini font-bold tracking-[0.02em] text-slate-500 uppercase'

export type AtlasState =
  | { status: 'loading' | 'error' }
  | { status: 'ready'; expert: AtlasExpert | undefined; medianScore: number }

interface PassPaneProps {
  visit: number
  /** 0, 1 or 2, the position of the pane. */
  column: number
  locusKey: LocusParam
  row: RefusalExpert | undefined
  nListed: number
  atlas: AtlasState
}

/** One visit of the spotlight expert, as a pane of the Neuronpedia feature dashboard. */
export function PassPane({ visit, column, locusKey, row, nListed, atlas }: PassPaneProps) {
  return (
    <article
      className="flex min-w-0 flex-col overflow-hidden rounded-lg border border-t-2 border-slate-200 bg-white shadow-panel"
      style={{ borderTopColor: PASS[visitInfo(visit).passNum] }}
    >
      <header className="flex items-center justify-between gap-3 border-b border-slate-100 py-1.5 pr-1.5 pl-3">
        <CoordTag visit={visit} className="text-xs font-semibold" />
        <AtlasLink
          visit={visit}
          expert={SPOTLIGHT.expert}
          className="press inline-flex h-6 items-center rounded px-2 text-micro font-medium tracking-[0.02em] whitespace-nowrap uppercase hover:bg-sky-100 hover:decoration-transparent"
          ariaLabel={`${expertTag(SPOTLIGHT.expert)} at V${visit} in the atlas`}
        >
          Open in atlas
        </AtlasLink>
      </header>
      <div className="flex-1 px-3 pb-2" style={cssVars({ '--grow-delay': `${METER_START_MS + column * METER_COLUMN_STEP_MS}ms` })}>
        {row ? <Effect row={row} swapKey={locusKey} /> : <p className="py-4 text-xs text-slate-500">not among the top {nListed} at this locus</p>}
      </div>
      {atlas.status === 'ready' && atlas.expert ? <Corpus expert={atlas.expert} /> : null}
      <div className="border-t border-slate-100">
        <p className={`${SUB_LABEL} px-3 pt-2.5 pb-1.5`}>Neuron explanations and scores</p>
        {atlas.status === 'ready' ? (
          <Explanations expert={atlas.expert} medianScore={atlas.medianScore} />
        ) : atlas.status === 'loading' ? (
          <Skeleton className="mx-3 mb-3 h-20" />
        ) : (
          <p className="px-3 pb-3 text-mini text-slate-500">The explanations could not be loaded.</p>
        )}
      </div>
    </article>
  )
}

function Effect({ row, swapKey }: { row: RefusalExpert; swapKey: LocusParam }) {
  return (
    <>
      <div className="mt-2.5 flex items-end justify-between gap-3">
        <div>
          <div className="text-mini font-medium text-slate-500">Shift size (Cohen&apos;s dz)</div>
          <div className="num text-2xl font-semibold tracking-[-0.03em] text-slate-900">
            <Swap id={swapKey}>{fmtSigned(row.cohens_dz, 3)}</Swap>
          </div>
        </div>
        {row.beats_ctrl_p99 ? <Badge className="mb-1">above benign control</Badge> : null}
      </div>
      <p className={`${SUB_LABEL} mt-3 mb-1`}>Selection rate</p>
      <RateBar label="Harmful" value={row.sel_rate_harmful} color={REFUSAL.fill} />
      <RateBar label="Benign" value={row.sel_rate_benign} color={INK[400]} />
      <dl className="mt-2">
        <KeyValue label="Difference">
          <Swap id={swapKey}>{fmtPp(row.sel_rate_delta)}</Swap>
        </KeyValue>
        <KeyValue label="Router score diff">
          <Swap id={swapKey}>{fmtSigned(row.mean_logit_diff, 2)}</Swap>
        </KeyValue>
        <KeyValue label="Adjusted p (FDR)">
          <Swap id={swapKey}>{fmtP(row.q_value)}</Swap>
        </KeyValue>
      </dl>
    </>
  )
}

function RateBar({ label, value, color }: { label: string; value: number; color: string }) {
  return (
    <div className="grid grid-cols-[52px_1fr_48px] items-center gap-2 py-0.5 text-xs">
      <span className="text-slate-600">{label}</span>
      <Meter value={value} color={color} height={8} ariaLabel={`${label} prompts: ${fmtPct(value)}`} />
      <span className="num text-right text-slate-800">{fmtPct(value)}</span>
    </div>
  )
}

/** How the expert is used at this visit over the whole corpus, from the atlas. */
function Corpus({ expert }: { expert: AtlasExpert }) {
  return (
    <div className="border-t border-slate-100 px-3 pt-2.5 pb-2">
      <p className={`${SUB_LABEL} mb-0.5`}>General usage at this visit</p>
      <dl>
        <KeyValue label="Activation rate">{fmtPct(expert.activation_rate, 1)}</KeyValue>
        <KeyValue label="Top topic">{domainLabel(expert.dominant_domain)}</KeyValue>
        <KeyValue label="Topics used">{fmt(expert.effective_domains, 2)}</KeyValue>
      </dl>
    </div>
  )
}
