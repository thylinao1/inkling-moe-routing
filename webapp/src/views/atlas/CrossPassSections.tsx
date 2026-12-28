import type { ReactNode } from 'react'
import type { CoreLayer, Handoff, PassSemanticDrift } from '../../data/types'
import { PASS_TEXT } from '../../lib/colors'
import { expertTag, fmt, fmtPct } from '../../lib/format'
import { Swap } from '../../ui'
import { Muted, SlotNote, SlotPane } from './parts'

interface HandoffEntry {
  transition: string
  color: string
  handoff: Handoff
}

function handoffsOf(layer: CoreLayer, expert: number): HandoffEntry[] {
  const involves = (handoff: Handoff): boolean => handoff.src_expert === expert || handoff.dst_expert === expert
  return [
    ...layer.top_handoffs_p1_p2.filter(involves).map((handoff) => ({ transition: 'P1→P2', color: PASS_TEXT[2], handoff })),
    ...layer.top_handoffs_p2_p3.filter(involves).map((handoff) => ({ transition: 'P2→P3', color: PASS_TEXT[3], handoff })),
  ]
}

function HandoffExpert({ id, current, onSelect }: { id: number; current: number; onSelect: (expert: number) => void }) {
  if (id === current) return <span className="px-1 font-semibold text-slate-900">{expertTag(id)}</span>
  return (
    <button
      type="button"
      aria-label={`Show expert ${expertTag(id)}`}
      onClick={() => onSelect(id)}
      className="tx press rounded px-1 font-medium text-sky-700 hover:bg-sky-100"
    >
      {expertTag(id)}
    </button>
  )
}

interface HandoffSectionProps {
  layer: CoreLayer
  expert: number
  onSelect: (expert: number) => void
  selection: string
  order: number
}

const HANDOFF_HELP = 'Top expert-to-expert switches from one pass to the next, ranked by how much more often tokens make that switch than chance.'

export function HandoffSection({ layer, expert, onSelect, selection, order }: HandoffSectionProps) {
  const entries = handoffsOf(layer, expert)
  const listed = Math.max(layer.top_handoffs_p1_p2.length, layer.top_handoffs_p2_p3.length)
  return (
    // With no entry for this expert, the pane prints the definition of the list itself.
    <SlotPane label="Pass-to-pass handoffs" help={entries.length === 0 ? undefined : HANDOFF_HELP} order={order}>
      <div key={selection} className="atlas-swap">
        {entries.length === 0 ? (
          <Muted>
            <span className="num">{expertTag(expert)}</span> is not among the top <span className="num">{listed}</span> expert switches at this layer on either pass transition. This list tracks pairs of different experts where tokens switch from the first to the second far more often than chance.
          </Muted>
        ) : (
          <>
            <ul className="space-y-1">
              {entries.map(({ transition, color, handoff }) => (
                <li key={`${transition}-${handoff.src_expert}-${handoff.dst_expert}`} className="grid grid-cols-[3rem_1fr_7.5rem_4.5rem] items-baseline gap-x-2 text-mini">
                  <span className="num font-medium" style={{ color }}>
                    {transition}
                  </span>
                  <span className="num whitespace-nowrap text-slate-500">
                    <HandoffExpert id={handoff.src_expert} current={expert} onSelect={onSelect} />→
                    <HandoffExpert id={handoff.dst_expert} current={expert} onSelect={onSelect} />
                  </span>
                  <span className="text-right whitespace-nowrap text-slate-500">
                    switch <span className="num text-slate-800">{fmtPct(handoff.cond_prob, 1)}</span>
                  </span>
                  <span className="text-right whitespace-nowrap text-slate-500">
                    <span className="num text-slate-800">{fmt(handoff.lift, 1)}x</span> avg
                  </span>
                </li>
              ))}
            </ul>
            <SlotNote>
              Among tokens that pick the first expert on one pass, switch is the share that move to the second on the next pass; x avg compares that rate to the second expert&apos;s usual rate.
            </SlotNote>
          </>
        )}
      </div>
    </SlotPane>
  )
}

function DriftCell({ label, color, children }: { label: string; color?: string; children: ReactNode }) {
  return (
    <div className="px-3 first:pl-0 last:pr-0">
      <dt className="num text-mini whitespace-nowrap text-slate-500" style={{ color }}>
        {label}
      </dt>
      <dd className="num text-xs whitespace-nowrap text-slate-900">{children}</dd>
    </div>
  )
}

interface DriftSectionProps {
  drift: PassSemanticDrift
  expert: number
  selection: string
  order: number
}

/** Similarity of the expert's explanations between passes, next to the null of different experts. */
export function DriftSection({ drift, expert, selection, order }: DriftSectionProps) {
  return (
    <SlotPane label="Same concepts across passes?" order={order}>
      <dl className="grid grid-cols-[1fr_1fr_1fr_auto] divide-x divide-slate-200">
        <DriftCell label="P1→P2" color={PASS_TEXT[2]}>
          <Swap id={selection}>{fmt(drift.per_expert_cos_p1_p2[expert], 3)}</Swap>
        </DriftCell>
        <DriftCell label="P2→P3" color={PASS_TEXT[3]}>
          <Swap id={selection}>{fmt(drift.per_expert_cos_p2_p3[expert], 3)}</Swap>
        </DriftCell>
        <DriftCell label="P1→P3">
          <Swap id={selection}>{fmt(drift.per_expert_cos_p1_p3[expert], 3)}</Swap>
        </DriftCell>
        <DriftCell label="Random pair">
          <Swap id={selection}>
            {fmt(drift.cross_expert_null_p1_p2_mean, 3)} ± {fmt(drift.cross_expert_null_p1_p2_std, 3)}
          </Swap>
        </DriftCell>
      </dl>
      <SlotNote>
        Compares this expert&apos;s average neuron explanations across Passes 1, 2, and 3. Scores near 0.99 (vs. about 0.82 for two unrelated experts) show its theme stays steady.
      </SlotNote>
    </SlotPane>
  )
}
