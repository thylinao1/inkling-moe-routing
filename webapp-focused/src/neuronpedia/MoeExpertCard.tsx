// Drop-in <MoeExpertCard /> component for Neuronpedia's feature-dashboard.tsx:402
// ({/* === MIXTURE OF EXPERTS */} slot). Zero app-state coupling: accepts visit,
// expert, detail data, optional highlightUnit, and optional navigation callbacks.

import { ArrowUpRight } from 'lucide-react'
import {
  coreVisitsOf,
  DOMAIN_COLORS,
  domainLabel,
  fmtNum,
  fmtPct,
  fmtSigned,
  PASS_COLORS,
  visibleToken,
  visitCoord,
  visitMeta,
} from './format'
import type { MoeExpertDetail } from './types'

const DOMAINS_ORDER = [
  'prose',
  'code',
  'math_symbolic',
  'multihop_reasoning',
  'multilingual',
  'conversational_instruction',
] as const

export interface MoeExpertCardProps {
  visit: number
  expert: number
  detail: MoeExpertDetail | null
  loading?: boolean
  error?: string | null
  /** Highlight a specific hidden unit (0..1151) when embedded inside a Neuronpedia neuron page. */
  highlightUnit?: number | null
  /** Compact layout for Neuronpedia's 1/3-width left column in feature-dashboard.tsx. */
  compact?: boolean
  onSelectVisit?: (visit: number) => void
  onSelectExpert?: (visit: number, expert: number) => void
  onOpenDashboardPreview?: () => void
}

function coherenceBadge(detail: MoeExpertDetail): { label: string; tone: string } {
  if (detail.is_s3_dormant) {
    return { label: 'Dormant on this visit', tone: 'bg-slate-100 text-slate-600' }
  }
  const z = detail.coherence_z_vs_null
  if (z === null) {
    return { label: 'Theme coherence measured on 16 anchor visits', tone: 'bg-slate-100 text-slate-500' }
  }
  if (z > 2) {
    return {
      label: `Coherent theme (${fmtSigned(z, 1)} SD vs. random)`,
      tone: 'border border-emerald-200 bg-emerald-50 text-emerald-800',
    }
  }
  if (z < -2) {
    return {
      label: `Broad hub (${fmtSigned(z, 1)} SD, spans topics)`,
      tone: 'border border-amber-200 bg-amber-50 text-amber-800',
    }
  }
  return { label: `Mixed theme (${fmtSigned(z, 1)} SD vs. random)`, tone: 'bg-slate-100 text-slate-700' }
}

export function MoeExpertCard({
  visit,
  expert,
  detail,
  loading = false,
  error = null,
  highlightUnit = null,
  compact = false,
  onSelectVisit,
  onSelectExpert,
  onOpenDashboardPreview,
}: MoeExpertCardProps) {
  const meta = visitMeta(visit)
  const passVisits = meta.isCore ? coreVisitsOf(meta.layer) : null

  if (error) {
    return (
      <div className="rounded-lg border border-rose-200 bg-rose-50 p-4 text-xs text-rose-700">
        Could not load routing details for Expert E{expert}: {error}
      </div>
    )
  }

  if (loading || !detail) {
    return (
      <div className="rounded-lg border border-slate-200 bg-white p-4">
        <div className="h-5 w-44 animate-pulse rounded bg-slate-100" />
        <div className="mt-2 h-4 w-72 animate-pulse rounded bg-slate-100" />
        <div className="mt-4 grid gap-3 sm:grid-cols-2">
          <div className="h-24 animate-pulse rounded-lg bg-slate-100" />
          <div className="h-24 animate-pulse rounded-lg bg-slate-100" />
        </div>
      </div>
    )
  }

  const badge = coherenceBadge(detail)
  const isUniversalHub = detail.activation_rate >= 0.4
  const firstLink = detail.top_pos[0]?.url ?? detail.top_neg[0]?.url
  const showRefusalBadge = detail.refusal.beats_ctrl_p99 && Math.abs(detail.refusal.cohens_dz) >= 0.5
  const hasHandoffs = detail.handoffs_in.length > 0 || detail.handoffs_out.length > 0

  return (
    <div
      data-testid="moe-expert-card"
      className={`rounded-lg border border-slate-200 bg-white ${compact ? 'p-3.5 text-xs' : 'p-4'}`}
    >
      {/* Header */}
      <div className="flex flex-wrap items-start justify-between gap-2 border-b border-slate-200 pb-3">
        <div className="min-w-0 flex-1">
          <div className="flex flex-wrap items-center gap-2">
            <span className="num text-base font-semibold text-slate-900">Expert E{detail.expert}</span>
            <span className="num rounded border border-slate-200 bg-slate-50 px-2 py-0.5 text-[11px] font-medium text-sky-700">
              {visitCoord(detail.visit)}
            </span>
            {highlightUnit !== null ? (
              <span className="num rounded bg-sky-100 px-2 py-0.5 text-[11px] font-semibold text-sky-800">
                Unit U{highlightUnit}
              </span>
            ) : null}
            {isUniversalHub ? (
              <span className="rounded-full bg-amber-100 px-2 py-0.5 text-[10px] font-semibold text-amber-900">
                Universal hub
              </span>
            ) : null}
          </div>

          {/* 1-line verified summary */}
          <p className="mt-1.5 text-sm font-medium text-slate-800">
            <span className="mr-1.5 text-[11px] font-semibold tracking-wide text-slate-500 uppercase">Key topics:</span>
            {detail.summary}
          </p>

          <p className="mt-1 text-xs text-slate-600">
            Fires on <strong className="num text-slate-900">{fmtPct(detail.activation_rate, 2)}</strong> of tokens
            {' '}(top-1: <span className="num">{fmtPct(detail.top1_rate, 2)}</span>)
            {detail.dominant_domain && detail.effective_domains !== null ? (
              <>
                {' '}· Top topic{' '}
                <strong className="text-slate-900">{domainLabel(detail.dominant_domain)}</strong> (
                <span className="num">{fmtNum(detail.effective_domains, 1)}</span> of 6 topics)
              </>
            ) : (
              <> · Not triggered in 600-prompt routing sample</>
            )}
          </p>

          {showRefusalBadge ? (
            <div className="mt-1.5 inline-flex flex-wrap items-center gap-1.5 rounded-md border border-rose-200 bg-rose-50 px-2 py-0.5 text-[11px] text-rose-900">
              <span className="font-semibold">
                {detail.refusal.cohens_dz > 0 ? 'Refusal-enriched' : 'Benign-enriched'}:
              </span>
              <span className="num">
                {fmtPct(detail.refusal.sel_rate_harmful, 0)} harmful vs. {fmtPct(detail.refusal.sel_rate_benign, 0)} benign
                {' '}({fmtSigned(detail.refusal.cohens_dz, 2)} SD)
              </span>
            </div>
          ) : null}
        </div>

        {/* All-36-core-visit Pass 1 / 2 / 3 switcher */}
        {passVisits && onSelectVisit ? (
          <div role="group" aria-label="Switch loop pass" className="inline-flex shrink-0 rounded-lg border border-slate-200 bg-slate-50 p-0.5">
            {passVisits.map((pv, idx) => {
              const isCur = pv === detail.visit
              return (
                <button
                  key={pv}
                  type="button"
                  onClick={() => onSelectVisit(pv)}
                  className={`rounded-md px-2 py-1 text-[11px] transition-colors ${
                    isCur ? 'bg-sky-700 font-semibold text-white' : 'text-slate-600 hover:bg-white hover:text-slate-900'
                  }`}
                >
                  P{idx + 1}
                </button>
              )
            })}
          </div>
        ) : null}
      </div>

      {/* Pass split + Topic affinity */}
      <div className={`mt-3 grid gap-3 ${compact ? 'grid-cols-1' : 'sm:grid-cols-2'}`}>
        <div className="rounded-lg border border-slate-200 bg-slate-50/50 p-3">
          <div className="flex items-center justify-between">
            <span className="text-[11px] font-semibold tracking-wide text-slate-500 uppercase">Pass split</span>
            <span className="num text-[10px] text-slate-400" title="Learned physical router gate bias shared across passes">
              Router bias {fmtSigned(detail.gate_bias, 3)}
            </span>
          </div>
          {detail.pass_share && detail.pass_rates && passVisits ? (
            <>
              <div className="mt-2 flex h-2.5 w-full overflow-hidden rounded-full bg-slate-200/70">
                {detail.pass_share.map((share, idx) => (
                  <div
                    key={idx}
                    style={{
                      width: `${share * 100}%`,
                      backgroundColor: PASS_COLORS[(idx + 1) as 1 | 2 | 3],
                    }}
                  />
                ))}
              </div>
              <div className="mt-2 grid grid-cols-3 gap-1 text-center">
                {passVisits.map((pv, idx) => {
                  const rate = detail.pass_rates?.[idx] ?? 0
                  const share = detail.pass_share?.[idx] ?? 0
                  const isCur = pv === detail.visit
                  return (
                    <button
                      key={pv}
                      type="button"
                      disabled={!onSelectVisit}
                      onClick={() => onSelectVisit?.(pv)}
                      className={`rounded px-1.5 py-1 transition-colors ${
                        isCur ? 'bg-white ring-1 ring-slate-200' : 'hover:bg-white/80'
                      }`}
                    >
                      <div className="num text-[10px] font-semibold" style={{ color: PASS_COLORS[(idx + 1) as 1 | 2 | 3] }}>
                        Pass {idx + 1}
                      </div>
                      <div className="num text-xs font-semibold text-slate-900">{fmtPct(rate, 1)}</div>
                      <div className="num text-[10px] text-slate-400">{fmtPct(share, 0)} share</div>
                    </button>
                  )
                })}
              </div>
            </>
          ) : (
            <p className="mt-2 text-xs text-slate-500">
              Single-run layer ({meta.stageName}), outside the 3-pass loop.
            </p>
          )}
        </div>

        {/* Fixed-scale symmetric topic affinity (-0.5 to +0.5) */}
        <div className="rounded-lg border border-slate-200 bg-slate-50/50 p-3">
          <div className="flex items-center justify-between">
            <span className="text-[11px] font-semibold tracking-wide text-slate-500 uppercase">Topic affinity</span>
            <span className="text-[10px] text-slate-400">Fixed −0.5 to +0.5 scale</span>
          </div>
          {detail.domain_npmi === null ? (
            <p className="mt-2 text-xs text-slate-500">Not selected on any token in the 600-prompt routing sample.</p>
          ) : (
            <div className="mt-2 space-y-1.5">
              {DOMAINS_ORDER.map((dom, idx) => {
                const val = detail.domain_npmi?.[idx] ?? 0
                const pct = Math.min(50, (Math.abs(val) / 0.5) * 50)
                const isDom = dom === detail.dominant_domain
                return (
                  <div key={dom} className="grid grid-cols-[80px_1fr_38px] items-center gap-2 text-[11px]">
                    <span className={isDom ? 'font-semibold text-slate-900' : 'text-slate-600'}>
                      {domainLabel(dom)}
                    </span>
                    <div className="relative h-1.5 rounded-full bg-slate-200/70">
                      <div className="absolute top-0 bottom-0 left-1/2 w-px bg-slate-400" />
                      <div
                        className="absolute top-0 bottom-0 rounded-full"
                        style={{
                          left: val >= 0 ? '50%' : `${50 - pct}%`,
                          width: `${pct}%`,
                          backgroundColor: val >= 0 ? (DOMAIN_COLORS[dom] ?? '#0284c7') : '#94a3b8',
                        }}
                      />
                    </div>
                    <span className="num text-right text-slate-600">{fmtSigned(val, 2)}</span>
                  </div>
                )
              })}
            </div>
          )}
        </div>
      </div>

      {/* Top triggering input & next-predicted words */}
      <div className="mt-3 rounded-lg border border-slate-200 bg-slate-50/50 p-3">
        <div className="flex flex-wrap items-center justify-between gap-2">
          <span className="text-[11px] font-semibold tracking-wide text-slate-500 uppercase">
            Top triggering tokens
          </span>
          <span className="text-[10px] text-slate-400">219 frequent non-template corpus tokens</span>
        </div>

        {detail.top_input_tokens.length === 0 && detail.top_next_tokens.length === 0 ? (
          <p className="mt-1.5 text-xs text-slate-500">
            {isUniversalHub
              ? 'Universal hub firing across nearly every token (no selective word trigger above baseline).'
              : 'No frequent token exceeded the enrichment threshold on this visit.'}
          </p>
        ) : (
          <div className={`mt-2 grid gap-2.5 ${compact ? 'grid-cols-1' : 'sm:grid-cols-2'}`}>
            <div>
              <div className="text-[10px] font-medium text-slate-500">Input word</div>
              <div className="mt-1 flex flex-wrap gap-1.5">
                {detail.top_input_tokens.length > 0 ? (
                  detail.top_input_tokens.map((t) => (
                    <span
                      key={`in-${t.token}`}
                      title={`Fires on ${fmtPct(t.rate, 0)} of "${t.token}" occurrences (${t.lift}x above baseline, n=${t.count})`}
                      className="num inline-flex items-center gap-1 rounded border border-sky-200 bg-white px-2 py-0.5 text-[11px] text-slate-800"
                    >
                      <span className="font-semibold text-sky-900">{visibleToken(t.token)}</span>
                      <span className="text-[10px] text-slate-500">×{t.lift.toFixed(1)}</span>
                    </span>
                  ))
                ) : (
                  <span className="text-[11px] text-slate-400">None above threshold</span>
                )}
              </div>
            </div>
            <div>
              <div className="text-[10px] font-medium text-slate-500">Next predicted word</div>
              <div className="mt-1 flex flex-wrap gap-1.5">
                {detail.top_next_tokens.length > 0 ? (
                  detail.top_next_tokens.map((t) => (
                    <span
                      key={`nx-${t.token}`}
                      title={`Fires on ${fmtPct(t.rate, 0)} of tokens before "${t.token}" (${t.lift}x above baseline, n=${t.count})`}
                      className="num inline-flex items-center gap-1 rounded border border-teal-200 bg-white px-2 py-0.5 text-[11px] text-slate-800"
                    >
                      <span className="font-semibold text-teal-900">{visibleToken(t.token)}</span>
                      <span className="text-[10px] text-slate-500">×{t.lift.toFixed(1)}</span>
                    </span>
                  ))
                ) : (
                  <span className="text-[11px] text-slate-400">None above threshold</span>
                )}
              </div>
            </div>
          </div>
        )}
      </div>

      {/* Co-firing & Pass-to-Pass Handoffs */}
      <div className={`mt-3 grid gap-3 ${compact ? 'grid-cols-1' : 'sm:grid-cols-2'}`}>
        <div className="rounded-lg border border-slate-200 bg-slate-50/50 p-3">
          <div className="flex items-center justify-between">
            <span className="text-[11px] font-semibold tracking-wide text-slate-500 uppercase">
              Co-firing peers (same visit)
            </span>
            <span className="text-[10px] text-slate-400">Ranked above baseline</span>
          </div>
          {detail.cofiring.length === 0 ? (
            <p className="mt-1.5 text-xs text-slate-500">
              {isUniversalHub
                ? 'Fires alongside nearly every expert, with no selective partner.'
                : 'No selective co-firing partner above threshold.'}
            </p>
          ) : (
            <div className="mt-2 flex flex-wrap gap-1.5">
              {detail.cofiring.map((peer) => (
                <button
                  key={peer.expert}
                  type="button"
                  onClick={() => onSelectExpert?.(detail.visit, peer.expert)}
                  title={`E${peer.expert}: ${peer.summary} (${fmtPct(peer.cond_prob, 0)} co-fire rate, ${peer.lift}x lift, n=${peer.count})`}
                  className="inline-flex max-w-full items-center gap-1.5 rounded-md border border-slate-200 bg-white px-2 py-1 text-left text-[11px] transition-colors hover:border-sky-300 hover:bg-sky-50"
                >
                  <span className="num font-semibold text-sky-700">E{peer.expert}</span>
                  <span className="num text-[10px] text-slate-500">
                    {fmtPct(peer.cond_prob, 0)} · ×{peer.lift.toFixed(1)}
                  </span>
                </button>
              ))}
            </div>
          )}
        </div>

        <div className="rounded-lg border border-slate-200 bg-slate-50/50 p-3">
          <div className="flex items-center justify-between">
            <span className="text-[11px] font-semibold tracking-wide text-slate-500 uppercase">
              Pass-to-pass handoffs
            </span>
            {detail.self_retention_out !== null ? (
              <span className="num text-[10px] text-slate-500">
                Stays E{detail.expert}: {fmtPct(detail.self_retention_out, 0)}
              </span>
            ) : detail.self_retention_in !== null ? (
              <span className="num text-[10px] text-slate-500">
                Kept from prev: {fmtPct(detail.self_retention_in, 0)}
              </span>
            ) : null}
          </div>
          {!meta.isCore ? (
            <p className="mt-1.5 text-xs text-slate-500">Outside the 3-pass loop (no cross-pass handoff).</p>
          ) : !hasHandoffs ? (
            <p className="mt-1.5 text-xs text-slate-500">No selective cross-pass handoff partner above threshold.</p>
          ) : (
            <div className="mt-2 space-y-1.5">
              {detail.handoffs_in.length > 0 ? (
                <div className="flex flex-wrap items-center gap-1">
                  <span className="mr-1 text-[10px] font-medium text-slate-500">From P{meta.passNum - 1}:</span>
                  {detail.handoffs_in.map((h) => (
                    <button
                      key={`in-${h.visit}-${h.expert}`}
                      type="button"
                      onClick={() => onSelectExpert?.(h.visit, h.expert)}
                      title={`V${h.visit} E${h.expert}: ${h.summary} (${fmtPct(h.cond_prob, 0)}, ${h.lift}x lift)`}
                      className="inline-flex items-center gap-1 rounded border border-indigo-200 bg-white px-1.5 py-0.5 text-[11px] hover:bg-indigo-50"
                    >
                      <span className="num font-semibold text-indigo-700">E{h.expert}</span>
                      <span className="num text-[10px] text-slate-500">×{h.lift.toFixed(1)}</span>
                    </button>
                  ))}
                </div>
              ) : null}
              {detail.handoffs_out.length > 0 ? (
                <div className="flex flex-wrap items-center gap-1">
                  <span className="mr-1 text-[10px] font-medium text-slate-500">To P{meta.passNum + 1}:</span>
                  {detail.handoffs_out.map((h) => (
                    <button
                      key={`out-${h.visit}-${h.expert}`}
                      type="button"
                      onClick={() => onSelectExpert?.(h.visit, h.expert)}
                      title={`V${h.visit} E${h.expert}: ${h.summary} (${fmtPct(h.cond_prob, 0)}, ${h.lift}x lift)`}
                      className="inline-flex items-center gap-1 rounded border border-amber-200 bg-white px-1.5 py-0.5 text-[11px] hover:bg-amber-50"
                    >
                      <span className="num font-semibold text-amber-800">E{h.expert}</span>
                      <span className="num text-[10px] text-slate-500">×{h.lift.toFixed(1)}</span>
                    </button>
                  ))}
                </div>
              ) : null}
            </div>
          )}
        </div>
      </div>

      {/* Top Neuronpedia Neurons */}
      <div className="mt-3 rounded-lg border border-slate-200 bg-slate-50/50 p-3">
        <div className="flex flex-wrap items-center justify-between gap-2">
          <span className="text-[11px] font-semibold tracking-wide text-slate-500 uppercase">
            Top neurons in E{detail.expert} ({detail.n_pos_scored.toLocaleString()} of 1,152 scored)
          </span>
          <span className={`rounded-full px-2 py-0.5 text-[10px] font-medium ${badge.tone}`}>{badge.label}</span>
        </div>

        {detail.is_s3_dormant ? (
          <p className="mt-2 text-xs text-slate-500">
            No scored neurons on this visit. Switch to Pass 3 to view its active neurons.
          </p>
        ) : (
          <ul className="mt-2 divide-y divide-slate-200/70">
            {[
              ...detail.top_pos.slice(0, compact ? 3 : 5).map((n) => ({ ...n, pole: 'POS' as const })),
              ...detail.top_neg.slice(0, compact ? 1 : 2).map((n) => ({ ...n, pole: 'NEG' as const })),
            ].map((neuron) => {
              const isHighlighted = highlightUnit !== null && neuron.unit === highlightUnit
              return (
                <li
                  key={`${neuron.pole}-${neuron.flat_index}`}
                  className={`flex items-baseline gap-2 py-1.5 text-xs ${
                    isHighlighted ? 'rounded bg-sky-50 px-1.5 -mx-1.5 ring-1 ring-sky-200' : ''
                  }`}
                >
                  <span
                    className={`rounded px-1.5 py-0.5 text-[10px] font-bold ${
                      neuron.pole === 'POS' ? 'bg-emerald-50 text-emerald-700' : 'bg-rose-50 text-rose-700'
                    }`}
                  >
                    {neuron.pole}
                  </span>
                  <a
                    href={neuron.url}
                    target="_blank"
                    rel="noopener noreferrer"
                    className="num inline-flex shrink-0 items-center gap-0.5 font-medium text-sky-700 hover:underline"
                  >
                    U{neuron.unit}
                    <ArrowUpRight aria-hidden className="size-3 opacity-70" />
                  </a>
                  <span className="min-w-0 flex-1 truncate text-slate-700" title={neuron.description}>
                    {neuron.description}
                  </span>
                  <span className="num shrink-0 text-[11px] text-slate-500">{fmtNum(neuron.jev_score, 2)}</span>
                </li>
              )
            })}
          </ul>
        )}
      </div>

      {/* Footer action bar */}
      <div className="mt-3 flex flex-wrap items-center justify-between gap-2">
        {onOpenDashboardPreview ? (
          <button
            type="button"
            onClick={onOpenDashboardPreview}
            className="inline-flex items-center gap-1.5 rounded-md border border-sky-200 bg-sky-50 px-2.5 py-1 text-xs font-medium text-sky-800 hover:bg-sky-100"
          >
            Preview inside Neuronpedia Feature Dashboard
          </button>
        ) : (
          <span />
        )}
        {firstLink ? (
          <a
            href={firstLink}
            target="_blank"
            rel="noopener noreferrer"
            className="inline-flex items-center gap-1 rounded-md px-2.5 py-1 text-xs font-medium text-sky-700 hover:bg-sky-50"
          >
            Open top neuron on Neuronpedia
            <ArrowUpRight aria-hidden className="size-3.5" />
          </a>
        ) : null}
      </div>
    </div>
  )
}
