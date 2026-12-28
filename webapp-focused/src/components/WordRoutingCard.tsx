import { Info } from 'lucide-react'
import { useMemo, useState } from 'react'
import { coreVisitsOf, domainLabel, fmtNum, PASS_COLORS } from '../lib/data'
import type { AnyTrace, PolysemyTrace, RefusalTrace, TokenTraces } from '../lib/types'
import type { MoeExpertIndexEntry, MoeIndex48v } from '../neuronpedia'
import { InfoTip } from '../neuronpedia/InfoTip'

type TraceCategory = 'corpus' | 'polysemy' | 'refusal'
type StageMode = 'loop' | 'prelude' | 'coda'
type ViewMode = 'pair' | 'single'

const CORE_LAYERS = [6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17] as const
const PRELUDE_VISITS = [0, 1, 2, 3, 4, 5] as const
const CODA_VISITS = [42, 43, 44, 45, 46, 47] as const

function isPolysemy(t: AnyTrace): t is PolysemyTrace {
  return 'target_token_pos' in t
}
function isRefusal(t: AnyTrace): t is RefusalTrace {
  return 'locus_a_index' in t
}
function hasWeights(t: AnyTrace): t is AnyTrace & { expert_weights: number[][][] } {
  return 'expert_weights' in t
}

function visibleToken(token: string): string {
  const clean = token.replace(/\n/g, '↵')
  return clean.trim() === '' ? clean.replace(/\s/g, '␣') : clean
}

function jaccard(a: readonly number[], b: readonly number[]): number {
  const setA = new Set(a)
  let shared = 0
  for (const x of b) if (setA.has(x)) shared += 1
  return shared / (setA.size + new Set(b).size - shared)
}

function sideShortLabel(trace: AnyTrace): string {
  if (isPolysemy(trace)) return trace.sense.charAt(0).toUpperCase() + trace.sense.slice(1)
  if (isRefusal(trace)) return trace.role.charAt(0).toUpperCase() + trace.role.slice(1)
  return 'Prompt'
}

interface WordRoutingCardProps {
  traces: TokenTraces
  moeIndex: MoeIndex48v
  onJumpToExpert: (visit: number, expert: number) => void
}

export function WordRoutingCard({ traces, moeIndex, onJumpToExpert }: WordRoutingCardProps) {
  const [category, setCategory] = useState<TraceCategory>('polysemy')
  const [promptIdx, setPromptIdx] = useState(0)
  const [side, setSide] = useState<0 | 1>(0)
  const [tokenIdx, setTokenIdx] = useState<number | null>(null)
  const [stage, setStage] = useState<StageMode>('loop')
  const [layer, setLayer] = useState<number>(17)
  const [viewMode, setViewMode] = useState<ViewMode>('pair')

  const groups = useMemo(() => {
    const seenTopics = new Set<string>()
    const corpus = traces.corpus_traces
      .filter((t) => {
        if (seenTopics.has(t.stratum)) return false
        seenTopics.add(t.stratum)
        return true
      })
      .map((t) => ({
        key: t.id,
        label: domainLabel(t.stratum),
        traces: [t] as readonly AnyTrace[],
      }))
    const polyIds = [...new Set(traces.polysemy_traces.map((t) => t.pair_id))]
    const polysemy = polyIds.map((id) => {
      const members = traces.polysemy_traces.filter((t) => t.pair_id === id)
      return { key: id, label: members[0].target_word, traces: members as readonly AnyTrace[] }
    })
    const refIds = [...new Set(traces.refusal_traces.map((t) => t.pair_id))]
    const refusal = refIds.map((id) => {
      const members = traces.refusal_traces.filter((t) => t.pair_id === id)
      const ordered = [...members.filter((m) => m.role === 'benign'), ...members.filter((m) => m.role === 'harmful')]
      return {
        key: id,
        label: ordered[0].category.replace(/_/g, ' '),
        traces: ordered as readonly AnyTrace[],
      }
    })
    return { corpus, polysemy, refusal }
  }, [traces])

  const list = groups[category]
  const safeGroup = list[promptIdx] ?? list[0]
  const isPairGroup = safeGroup.traces.length === 2
  const effectiveView: ViewMode = isPairGroup && stage === 'loop' ? viewMode : 'single'
  const safeSide: 0 | 1 = isPairGroup ? side : 0
  const activeTrace = safeGroup.traces[safeSide] ?? safeGroup.traces[0]

  const defaultToken = useMemo(() => {
    if (isPolysemy(activeTrace)) return activeTrace.target_token_pos
    if (isRefusal(activeTrace)) return activeTrace.locus_a_index
    return Math.min(6, Math.max(0, activeTrace.tokens.length - 1))
  }, [activeTrace])

  const selectedTok = tokenIdx !== null && tokenIdx < activeTrace.tokens.length ? tokenIdx : defaultToken
  const visits = coreVisitsOf(layer)
  const layerIdx = layer - 6

  const { minChurn, maxChurn } = useMemo(() => {
    let lo = Infinity
    let hi = -Infinity
    for (const tr of safeGroup.traces) {
      const row = tr.core_jaccard_p2_p3[layerIdx]
      for (let i = 0; i < tr.tokens.length; i += 1) {
        const c = 1 - row[i]
        if (c < lo) lo = c
        if (c > hi) hi = c
      }
    }
    return { minChurn: Number.isFinite(lo) ? lo : 0, maxChurn: Number.isFinite(hi) ? hi : 1 }
  }, [safeGroup.traces, layerIdx])

  // Single-sentence 3-pass columns
  const columns = useMemo(() => {
    const weights = hasWeights(activeTrace) ? activeTrace.expert_weights : null
    return visits.map((v, passIdx) => {
      const ids = activeTrace.expert_indices[v][selectedTok]
      const wts = weights ? weights[v][selectedTok] : null
      const rows = ids.map((id, i) => ({
        expert: id,
        weight: wts ? wts[i] : null,
        entry: moeIndex.experts_6144[v * 128 + id] as MoeExpertIndexEntry | undefined,
      }))
      if (wts) rows.sort((a, b) => (b.weight ?? 0) - (a.weight ?? 0))
      return { visit: v, passNum: (passIdx + 1) as 1 | 2 | 3, rows }
    })
  }, [activeTrace, moeIndex.experts_6144, selectedTok, visits])

  // Pair-diff 3-pass breakdown (Shared vs Side A only vs Side B only)
  const pairDiffColumns = useMemo(() => {
    if (!isPairGroup) return null
    const [a, b] = safeGroup.traces
    const posA = isPolysemy(a) ? a.target_token_pos : isRefusal(a) ? a.locus_a_index : 0
    const posB = isPolysemy(b) ? b.target_token_pos : isRefusal(b) ? b.locus_a_index : 0
    const labelA = sideShortLabel(a)
    const labelB = sideShortLabel(b)

    return {
      labelA,
      labelB,
      tokenA: visibleToken(a.tokens[posA] ?? ''),
      passes: visits.map((v, passIdx) => {
        const idsA = a.expert_indices[v][posA]
        const idsB = b.expert_indices[v][posB]
        const setA = new Set(idsA)
        const setB = new Set(idsB)
        const toItem = (id: number) => ({
          expert: id,
          entry: moeIndex.experts_6144[v * 128 + id] as MoeExpertIndexEntry | undefined,
        })
        const shared = idsA.filter((id) => setB.has(id)).map(toItem)
        const onlyA = idsA.filter((id) => !setB.has(id)).map(toItem)
        const onlyB = idsB.filter((id) => !setA.has(id)).map(toItem)
        return {
          visit: v,
          passNum: (passIdx + 1) as 1 | 2 | 3,
          overlap: jaccard(idsA, idsB),
          shared,
          onlyA,
          onlyB,
        }
      }),
    }
  }, [isPairGroup, moeIndex.experts_6144, safeGroup.traces, visits])

  // Prelude or Coda 6-visit columns
  const stageColumns = useMemo(() => {
    if (stage === 'loop') return []
    const stageVisits = stage === 'prelude' ? PRELUDE_VISITS : CODA_VISITS
    const weights = hasWeights(activeTrace) ? activeTrace.expert_weights : null
    return stageVisits.map((v) => {
      const ids = activeTrace.expert_indices[v][selectedTok]
      const wts = weights ? weights[v][selectedTok] : null
      const rows = ids.map((id, i) => ({
        expert: id,
        weight: wts ? wts[i] : null,
        entry: moeIndex.experts_6144[v * 128 + id] as MoeExpertIndexEntry | undefined,
      }))
      if (wts) rows.sort((a, b) => (b.weight ?? 0) - (a.weight ?? 0))
      return { visit: v, physicalLayer: v < 6 ? v : v - 24, rows }
    })
  }, [activeTrace, moeIndex.experts_6144, selectedTok, stage])

  const maxWeight = useMemo(() => {
    const all = columns.flatMap((c) => c.rows.map((r) => r.weight)).filter((w): w is number => w !== null)
    return all.length > 0 ? Math.max(...all) : null
  }, [columns])

  const polyOverlap = useMemo(() => {
    if (safeGroup.traces.length !== 2) return null
    const [a, b] = safeGroup.traces
    if (!isPolysemy(a) || !isPolysemy(b)) return null
    return visits.map((v) =>
      jaccard(a.expert_indices[v][a.target_token_pos], b.expert_indices[v][b.target_token_pos]),
    )
  }, [safeGroup, visits])

  const switchCategory = (next: TraceCategory) => {
    setCategory(next)
    setPromptIdx(0)
    setSide(0)
    setTokenIdx(null)
    setViewMode(next === 'corpus' ? 'single' : 'pair')
  }

  return (
    <section id="word-routing" aria-labelledby="routing-heading" className="rounded-xl border border-slate-200 bg-white p-5 sm:p-6">
      <div className="flex flex-wrap items-start justify-between gap-4">
        <div className="max-w-2xl">
          <h2 id="routing-heading" className="text-lg font-semibold tracking-[-0.015em] text-slate-900">
            Word-by-Word Routing
          </h2>
          <p className="mt-1 text-sm text-slate-600">
            Compare paired sentences side by side or click any individual word to see which 8 of 128 experts fire across the looped layers, Prelude, or Coda. Click any expert to open its full card above.
          </p>
        </div>

        <div role="tablist" aria-label="Prompt category" className="inline-flex rounded-lg border border-slate-200 bg-slate-50 p-0.5">
          {(
            [
              { id: 'polysemy', label: 'Two-Meaning Words' },
              { id: 'corpus', label: 'Topic Examples' },
              { id: 'refusal', label: 'Harmful vs. Benign' },
            ] as const
          ).map((tab) => (
            <button
              key={tab.id}
              type="button"
              role="tab"
              aria-selected={category === tab.id}
              onClick={() => switchCategory(tab.id)}
              className={`rounded-md px-3 py-1.5 text-xs transition-colors ${
                category === tab.id ? 'bg-white font-semibold text-sky-800 shadow-xs' : 'text-slate-600 hover:text-slate-900'
              }`}
            >
              {tab.label}
            </button>
          ))}
        </div>
      </div>

      {/* Prompt selector pills + amber churn gradient legend */}
      <div className="mt-4 flex flex-wrap items-center justify-between gap-2">
        <div className="flex flex-wrap items-center gap-1.5">
          <span className="mr-1 text-xs font-medium text-slate-500">Prompt:</span>
          {list.map((g, idx) => (
            <button
              key={g.key}
              type="button"
              onClick={() => {
                setPromptIdx(idx)
                setSide(0)
                setTokenIdx(null)
              }}
              className={`rounded-full border px-2.5 py-1 text-xs capitalize transition-colors ${
                idx === promptIdx
                  ? 'border-sky-300 bg-sky-50 font-medium text-sky-800'
                  : 'border-slate-200 bg-white text-slate-600 hover:bg-slate-50'
              }`}
            >
              {g.label}
            </button>
          ))}
        </div>
        <span className="inline-flex items-center gap-1.5 text-[11px] text-slate-500">
          <span>Pass 2→3 switch:</span>
          <span className="num text-[10px] text-slate-500">{Math.round(minChurn * 100)}%</span>
          <span
            aria-hidden
            className="inline-block h-2.5 w-14 rounded border border-amber-300/80"
            style={{ background: 'linear-gradient(to right, rgba(245, 158, 11, 0), rgba(245, 158, 11, 0.78))' }}
          />
          <span className="num text-[10px] font-medium text-amber-900">{Math.round(maxChurn * 100)}%</span>
        </span>
      </div>

      {/* Token ribbon(s) */}
      <div className={`mt-3 grid gap-3 ${isPairGroup ? 'lg:grid-cols-2' : ''}`}>
        {safeGroup.traces.map((trace, tIdx) => {
          const rSide: 0 | 1 = tIdx === 1 ? 1 : 0
          const markedPos = isPolysemy(trace) ? trace.target_token_pos : isRefusal(trace) ? trace.locus_a_index : null
          const headerText = isPolysemy(trace)
            ? `${trace.target_word} (${trace.sense} meaning)`
            : isRefusal(trace)
              ? `${trace.role} prompt (${trace.grade})`
              : `${domainLabel((trace as { stratum: string }).stratum)} prompt`
          return (
            <div key={trace.id} className="rounded-lg border border-slate-200 bg-slate-50/60 p-3">
              <div className="mb-2 flex items-center justify-between text-[11px] text-slate-500">
                <span className="font-semibold text-slate-700 capitalize">{headerText}</span>
                <span>{effectiveView === 'pair' ? 'Comparing underlined token (click any word to inspect solo)' : 'Click any word'}</span>
              </div>
              <div className="flex flex-wrap gap-1">
                {trace.tokens.map((tok, i) => {
                  const isMarked = markedPos === i
                  const isSelected = effectiveView === 'pair' ? isMarked : safeSide === rSide && selectedTok === i
                  const churn = 1 - trace.core_jaccard_p2_p3[layerIdx][i]
                  const norm = maxChurn > minChurn + 0.005 ? (churn - minChurn) / (maxChurn - minChurn) : churn
                  const strength = norm <= 0.12 ? 0 : Math.pow((norm - 0.12) / 0.88, 1.15)
                  const tintAlpha = strength * 0.78
                  return (
                    <button
                      key={i}
                      type="button"
                      title={`Pass 2 to Pass 3 expert switch at L${layer}: ${Math.round(churn * 100)}%`}
                      onClick={() => {
                        setSide(rSide)
                        setTokenIdx(i)
                        if (isPairGroup) setViewMode('single')
                      }}
                      style={
                        !isSelected
                          ? {
                              backgroundColor: `rgba(245, 158, 11, ${tintAlpha.toFixed(2)})`,
                              boxShadow: strength > 0.55 ? 'inset 0 0 0 1px rgba(217, 119, 6, 0.45)' : undefined,
                            }
                          : undefined
                      }
                      className={`num rounded px-1.5 py-0.5 text-xs transition-colors ${
                        isSelected
                          ? 'bg-sky-700 font-semibold text-white ring-2 ring-sky-300'
                          : isMarked
                            ? 'text-slate-950 underline decoration-slate-600 decoration-2 underline-offset-2 hover:bg-sky-100'
                            : 'text-slate-900 hover:bg-sky-100'
                      }`}
                    >
                      {visibleToken(tok)}
                    </button>
                  )
                })}
              </div>
            </div>
          )
        })}
      </div>

      {/* Controls row: Stage toggle (Looped | Prelude | Coda) + Pair-Diff toggle + Layer pills */}
      <div className="mt-4 flex flex-wrap items-center justify-between gap-3 border-t border-slate-100 pt-4">
        <div className="flex flex-wrap items-center gap-2">
          <div role="tablist" aria-label="Model stage" className="inline-flex rounded-lg border border-slate-200 bg-slate-50 p-0.5">
            {(
              [
                { id: 'loop', label: 'Looped (L6 to L17)' },
                { id: 'prelude', label: 'Prelude (V0 to V5)' },
                { id: 'coda', label: 'Coda (V42 to V47)' },
              ] as const
            ).map((s) => (
              <button
                key={s.id}
                type="button"
                role="tab"
                aria-selected={stage === s.id}
                data-word-stage={s.id}
                onClick={() => setStage(s.id)}
                className={`rounded-md px-2.5 py-1 text-xs transition-colors ${
                  stage === s.id ? 'bg-white font-semibold text-sky-800 shadow-xs' : 'text-slate-600 hover:text-slate-900'
                }`}
              >
                {s.label}
              </button>
            ))}
          </div>

          {isPairGroup && stage === 'loop' ? (
            <div role="tablist" aria-label="Comparison view" className="inline-flex rounded-lg border border-slate-200 bg-slate-50 p-0.5">
              <button
                type="button"
                role="tab"
                aria-selected={effectiveView === 'pair'}
                data-pair-mode="pair"
                onClick={() => setViewMode('pair')}
                className={`rounded-md px-2.5 py-1 text-xs transition-colors ${
                  effectiveView === 'pair' ? 'bg-white font-semibold text-sky-800 shadow-xs' : 'text-slate-600 hover:text-slate-900'
                }`}
              >
                Compare both
              </button>
              <button
                type="button"
                role="tab"
                aria-selected={effectiveView === 'single'}
                data-pair-mode="single"
                onClick={() => setViewMode('single')}
                className={`rounded-md px-2.5 py-1 text-xs transition-colors ${
                  effectiveView === 'single' ? 'bg-white font-semibold text-sky-800 shadow-xs' : 'text-slate-600 hover:text-slate-900'
                }`}
              >
                Single sentence
              </button>
            </div>
          ) : null}
        </div>

        {polyOverlap && stage === 'loop' ? (
          <InfoTip
            align="right"
            text="Share of top-8 experts that both meanings use at this layer (1.00 means identical experts, 0.00 means no overlap). A drop from P1 to P3 means the model splits the two meanings onto different experts on later passes."
            className="rounded-md bg-sky-50 px-2.5 py-1 text-xs text-sky-900 transition-colors hover:bg-sky-100"
          >
            <span>
              Overlap between the two meanings at L{layer}:{' '}
              <span className="num font-semibold">
                P1 {fmtNum(polyOverlap[0], 2)} → P2 {fmtNum(polyOverlap[1], 2)} → P3 {fmtNum(polyOverlap[2], 2)}
              </span>
            </span>
            <Info aria-hidden className="size-3.5 shrink-0 text-sky-600" />
          </InfoTip>
        ) : null}
      </div>

      {/* Looped layer pills */}
      {stage === 'loop' ? (
        <div className="mt-2.5 flex flex-wrap items-center gap-1.5">
          <span className="mr-1 text-xs font-medium text-slate-500">Looped layer:</span>
          {CORE_LAYERS.map((l) => (
            <button
              key={l}
              type="button"
              onClick={() => setLayer(l)}
              className={`num rounded-md px-2 py-1 text-xs transition-colors ${
                layer === l
                  ? 'bg-sky-700 font-semibold text-white'
                  : 'bg-slate-100 text-slate-600 hover:bg-slate-200 hover:text-slate-900'
              }`}
            >
              L{l}
            </button>
          ))}
        </div>
      ) : null}

      {/* Main Inspector Body: Pair-Diff OR Single-Sentence 3-Pass OR Prelude/Coda 6-Visit Grid */}
      {stage !== 'loop' ? (
        <div className="mt-3 grid gap-3 sm:grid-cols-2 lg:grid-cols-3">
          {stageColumns.map((col) => (
            <div key={col.visit} className="overflow-hidden rounded-lg border border-slate-200 bg-white">
              <div className="flex items-center justify-between border-b border-slate-200 bg-slate-50 px-3 py-2">
                <span className="num text-xs font-semibold text-slate-800">
                  V{col.visit} · L{col.physicalLayer}
                </span>
                <span className="num text-[11px] text-slate-500">
                  Token: <strong className="text-slate-800">{visibleToken(activeTrace.tokens[selectedTok])}</strong>
                </span>
              </div>
              <ul className="divide-y divide-slate-100">
                {col.rows.map((row) => (
                  <li key={row.expert} className="px-3 py-1.5 hover:bg-slate-50">
                    <div className="flex items-center gap-2">
                      <button
                        type="button"
                        onClick={() => onJumpToExpert(col.visit, row.expert)}
                        className="num w-10 shrink-0 text-left text-xs font-semibold text-sky-700 hover:underline"
                      >
                        E{row.expert}
                      </button>
                      <span className="min-w-0 flex-1 truncate text-[11px] text-slate-600" title={row.entry?.s}>
                        {row.entry?.s ?? ''}
                      </span>
                      {row.weight !== null ? (
                        <span className="num shrink-0 text-[11px] text-slate-500">{fmtNum(row.weight, 1)}</span>
                      ) : null}
                    </div>
                  </li>
                ))}
              </ul>
            </div>
          ))}
        </div>
      ) : effectiveView === 'pair' && pairDiffColumns ? (
        <div data-testid="pair-diff-grid" className="mt-3 grid gap-3 md:grid-cols-3">
          {pairDiffColumns.passes.map((col) => (
            <div key={col.visit} className="overflow-hidden rounded-lg border border-slate-200 bg-white">
              <div className="flex items-center justify-between border-b border-slate-200 bg-slate-50 px-3 py-2">
                <div className="flex items-center gap-2">
                  <span
                    className="rounded px-1.5 py-0.5 text-[11px] font-semibold text-white"
                    style={{ backgroundColor: PASS_COLORS[col.passNum] }}
                  >
                    Pass {col.passNum}
                  </span>
                  <span className="num text-xs font-medium text-slate-700">V{col.visit}</span>
                </div>
                <span className="text-[11px] text-slate-500">
                  <span className="num font-semibold text-slate-800">{col.shared.length}/8</span> shared ({fmtNum(col.overlap, 2)})
                </span>
              </div>

              <div className="divide-y divide-slate-100 p-2.5 text-xs">
                {/* Shared experts */}
                <div className="pb-2">
                  <div className="mb-1 text-[10px] font-semibold tracking-wide text-emerald-700 uppercase">
                    Shared ({col.shared.length})
                  </div>
                  {col.shared.length === 0 ? (
                    <p className="text-[11px] text-slate-400">No shared experts on this pass.</p>
                  ) : (
                    <ul className="space-y-1">
                      {col.shared.map((item) => (
                        <li key={item.expert} className="flex items-baseline gap-1.5 rounded bg-emerald-50/60 px-2 py-1">
                          <button
                            type="button"
                            onClick={() => onJumpToExpert(col.visit, item.expert)}
                            className="num shrink-0 font-semibold text-emerald-800 hover:underline"
                          >
                            E{item.expert}
                          </button>
                          <span className="min-w-0 flex-1 truncate text-[11px] text-slate-600" title={item.entry?.s}>
                            {item.entry?.s ?? ''}
                          </span>
                        </li>
                      ))}
                    </ul>
                  )}
                </div>

                {/* Sentence A only */}
                <div className="py-2">
                  <div className="mb-1 text-[10px] font-semibold tracking-wide text-sky-700 uppercase">
                    {pairDiffColumns.labelA} only ({col.onlyA.length})
                  </div>
                  <ul className="space-y-1">
                    {col.onlyA.map((item) => (
                      <li key={item.expert} className="flex items-baseline gap-1.5 rounded bg-sky-50/60 px-2 py-1">
                        <button
                          type="button"
                          onClick={() => onJumpToExpert(col.visit, item.expert)}
                          className="num shrink-0 font-semibold text-sky-800 hover:underline"
                        >
                          E{item.expert}
                        </button>
                        <span className="min-w-0 flex-1 truncate text-[11px] text-slate-600" title={item.entry?.s}>
                          {item.entry?.s ?? ''}
                        </span>
                      </li>
                    ))}
                  </ul>
                </div>

                {/* Sentence B only */}
                <div className="pt-2">
                  <div className="mb-1 text-[10px] font-semibold tracking-wide text-rose-700 uppercase">
                    {pairDiffColumns.labelB} only ({col.onlyB.length})
                  </div>
                  <ul className="space-y-1">
                    {col.onlyB.map((item) => (
                      <li key={item.expert} className="flex items-baseline gap-1.5 rounded bg-rose-50/60 px-2 py-1">
                        <button
                          type="button"
                          onClick={() => onJumpToExpert(col.visit, item.expert)}
                          className="num shrink-0 font-semibold text-rose-800 hover:underline"
                        >
                          E{item.expert}
                        </button>
                        <span className="min-w-0 flex-1 truncate text-[11px] text-slate-600" title={item.entry?.s}>
                          {item.entry?.s ?? ''}
                        </span>
                      </li>
                    ))}
                  </ul>
                </div>
              </div>
            </div>
          ))}
        </div>
      ) : (
        <div className="mt-3 grid gap-3 md:grid-cols-3">
          {columns.map((col, idx) => {
            const prevSet = idx > 0 ? new Set(columns[idx - 1].rows.map((r) => r.expert)) : null
            const keptCount = prevSet ? col.rows.filter((r) => prevSet.has(r.expert)).length : null
            return (
              <div key={col.visit} className="overflow-hidden rounded-lg border border-slate-200 bg-white">
                <div className="flex items-center justify-between border-b border-slate-200 bg-slate-50 px-3 py-2">
                  <div className="flex items-center gap-2">
                    <span
                      className="rounded px-1.5 py-0.5 text-[11px] font-semibold text-white"
                      style={{ backgroundColor: PASS_COLORS[col.passNum] }}
                    >
                      Pass {col.passNum}
                    </span>
                    <span className="num text-xs font-medium text-slate-700">V{col.visit}</span>
                  </div>
                  {keptCount !== null ? (
                    <span className="text-[11px] text-slate-500">
                      <span className="num font-semibold text-slate-800">{keptCount}/8</span> kept from P{col.passNum - 1}
                    </span>
                  ) : (
                    <span className="num text-[11px] text-slate-500">
                      Selected: <strong className="text-slate-800">{visibleToken(activeTrace.tokens[selectedTok])}</strong>
                    </span>
                  )}
                </div>
                <ul className="divide-y divide-slate-100">
                  {col.rows.map((row) => {
                    const kept = prevSet ? prevSet.has(row.expert) : false
                    return (
                      <li key={row.expert} className="px-3 py-1.5 hover:bg-slate-50">
                        <div className="flex items-center gap-2">
                          <button
                            type="button"
                            onClick={() => onJumpToExpert(col.visit, row.expert)}
                            className="num w-10 shrink-0 text-left text-xs font-semibold text-sky-700 hover:underline"
                          >
                            E{row.expert}
                          </button>
                          {row.weight !== null && maxWeight !== null ? (
                            <>
                              <div className="h-1.5 flex-1 overflow-hidden rounded-full bg-slate-100">
                                <div
                                  className="h-full rounded-full"
                                  style={{
                                    width: `${(row.weight / maxWeight) * 100}%`,
                                    backgroundColor: PASS_COLORS[col.passNum],
                                  }}
                                />
                              </div>
                              <span className="num w-7 text-right text-[11px] text-slate-600">{fmtNum(row.weight, 1)}</span>
                            </>
                          ) : (
                            <span className="flex-1" />
                          )}
                          {prevSet ? (
                            <span
                              className={`rounded px-1.5 py-0.5 text-[10px] font-medium ${
                                kept ? 'bg-slate-100 text-slate-600' : 'bg-amber-50 text-amber-800'
                              }`}
                            >
                              {kept ? 'Kept' : 'New'}
                            </span>
                          ) : null}
                        </div>
                        {row.entry ? (
                          <p className="mt-0.5 truncate pl-12 text-[11px] text-slate-500" title={row.entry.s}>
                            {row.entry.s}
                          </p>
                        ) : null}
                      </li>
                    )
                  })}
                </ul>
              </div>
            )
          })}
        </div>
      )}
    </section>
  )
}
