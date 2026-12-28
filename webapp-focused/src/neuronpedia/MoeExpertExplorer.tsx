// HeadVis-style "MoE Expert Explorer" for /inkling-2-mini.
// Combines:
//   1. Global cross-visit search across all 6,144 (visit, expert) entries
//   2. HeadVis-aligned "Find Expert By Metric" selector + Top-N grid
//   3. All-48-visit selector + 128-expert list with verified 1-line summaries
//   4. Live <MoeExpertCard /> + "Preview in Neuronpedia Feature Dashboard" modal

import { Search, SlidersHorizontal, X } from 'lucide-react'
import { useEffect, useMemo, useRef, useState } from 'react'
import {
  DOMAIN_COLORS,
  domainLabel,
  fmtNum,
  fmtPct,
  fmtSigned,
  INKLING_LAYERS,
  visitCoord,
  visitMeta,
} from './format'
import { FeatureDashboardPreview } from './FeatureDashboardPreview'
import { MoeExpertCard } from './MoeExpertCard'
import type {
  ExpertMetricKey,
  MoeExpertIndexEntry,
  MoeIndex48v,
  MoeVisitDetail,
} from './types'

interface MetricSpec {
  key: ExpertMetricKey
  label: string
  shortLabel: string
  hint: string
  scoreOf: (e: MoeExpertIndexEntry, currentVisit: number) => number | null
  formatVal: (val: number, e: MoeExpertIndexEntry) => string
}

const METRIC_SPECS: readonly MetricSpec[] = [
  {
    key: 'hubs_p1_p2',
    label: 'Pass 1 & 2 Hubs',
    shortLabel: 'P1/P2 Hubs',
    hint: 'Core experts on Pass 1 or Pass 2 firing on at least 40% of all tokens.',
    scoreOf: (e) => {
      const m = visitMeta(e.v)
      if (!m.isCore || m.passNum === 3 || e.r < 0.4) return null
      return e.r
    },
    formatVal: (val) => fmtPct(val, 1),
  },
  {
    key: 'pass3_locked',
    label: 'Pass 3 Specialists',
    shortLabel: 'Pass 3 Locked',
    hint: 'Core experts with at least 70% of their activations concentrated on Pass 3.',
    scoreOf: (e) => {
      const m = visitMeta(e.v)
      if (!m.isCore || m.passNum !== 3 || !e.ps || e.ps[2] < 0.7 || e.r < 0.005) return null
      return e.r
    },
    formatVal: (val, e) => `${fmtPct(val, 1)} (${fmtPct(e.ps?.[2], 0)} P3)`,
  },
  {
    key: 'topic_specialists',
    label: 'Topic Specialists',
    shortLabel: 'Topic Focused',
    hint: 'Active experts (rate >= 2%) concentrated most tightly onto a single topic (fewest effective topics).',
    scoreOf: (e) => {
      if (e.r < 0.02 || e.ed === null) return null
      return 6 - e.ed
    },
    formatVal: (_val, e) => `${fmtNum(e.ed, 2)} topics`,
  },
  {
    key: 'refusal_shifted',
    label: 'Refusal-Shifted',
    shortLabel: 'Refusal-Shifted',
    hint: 'Experts beating the benign topic-shift control (harmful vs. benign prompt ending), ranked by effect size.',
    scoreOf: (e) => {
      if (e.rc !== 1) return null
      return Math.abs(e.rd)
    },
    formatVal: (_val, e) => `${fmtSigned(e.rd, 2)} SD`,
  },
  {
    key: 'theme_coherence',
    label: 'Highest Theme Coherence',
    shortLabel: 'Theme Coherence',
    hint: 'Experts whose neurons share one clear topic much more often than a random group of neurons (measured on 16 key visits).',
    scoreOf: (e) => (e.cz !== null ? e.cz : null),
    formatVal: (val) => `${fmtSigned(val, 1)} SD`,
  },
  {
    key: 'visit_active',
    label: 'Most Active at Visit',
    shortLabel: 'Active at Visit',
    hint: 'Most frequently routed experts on the currently selected visit.',
    scoreOf: (e, curVisit) => (e.v === curVisit && e.r > 0 ? e.r : null),
    formatVal: (val) => fmtPct(val, 1),
  },
]

const SPOTLIGHTS = [
  { label: 'L11 E53 · Refusal', visit: 35, expert: 53 },
  { label: 'L17 E124 · P1/P2 Hub', visit: 17, expert: 124 },
  { label: 'L17 E3 · Pass 2 Hub', visit: 29, expert: 3 },
  { label: 'L17 E24 · Pass 3 Units', visit: 41, expert: 24 },
  { label: 'V24 E22 · Python Code', visit: 24, expert: 22 },
  { label: 'V42 E103 · SQL Keys', visit: 42, expert: 103 },
] as const

const VISIT_GROUPS = [
  { label: 'Prelude (V0 to V5)', visits: INKLING_LAYERS.before },
  { label: 'Pass 1 (V6 to V17)', visits: INKLING_LAYERS.passes[0] },
  { label: 'Pass 2 (V18 to V29)', visits: INKLING_LAYERS.passes[1] },
  { label: 'Pass 3 (V30 to V41)', visits: INKLING_LAYERS.passes[2] },
  { label: 'Coda (V42 to V47)', visits: INKLING_LAYERS.after },
] as const

export interface MoeExpertExplorerProps {
  index: MoeIndex48v
  visit: number
  expert: number
  visitDetail: MoeVisitDetail | null
  visitLoading: boolean
  visitError: string | null
  onSelect: (visit: number, expert: number) => void
}

function searchAll6144(
  entries: readonly MoeExpertIndexEntry[],
  domains: readonly string[],
  rawQuery: string,
): MoeExpertIndexEntry[] {
  const q = rawQuery.trim().toLowerCase()
  if (!q) return []

  // Exact coordinate pattern: "v35 e53", "v35 53", "l11 e53", "35/53"
  const veMatch = /^v(\d+)\s*[e/]?\s*(\d+)$/.exec(q)
  if (veMatch) {
    const tv = Number(veMatch[1])
    const te = Number(veMatch[2])
    return entries.filter((x) => x.v === tv && x.e === te)
  }
  const leMatch = /^l(\d+)\s+e?(\d+)$/.exec(q)
  if (leMatch) {
    const tl = Number(leMatch[1])
    const te = Number(leMatch[2])
    return entries.filter((x) => visitMeta(x.v).layer === tl && x.e === te)
  }
  const expertNumMatch = /^e?(\d+)$/.exec(q)
  if (expertNumMatch) {
    const te = Number(expertNumMatch[1])
    if (te >= 0 && te < 128) {
      return entries.filter((x) => x.e === te).sort((a, b) => b.r - a.r)
    }
  }

  const terms = q.split(/\s+/).filter(Boolean)
  const scored: { entry: MoeExpertIndexEntry; score: number }[] = []
  for (const entry of entries) {
    const domStr = entry.d !== null ? domainLabel(domains[entry.d]).toLowerCase() : ''
    const summaryLow = entry.s.toLowerCase()
    const kwLow = entry.kw.toLowerCase()
    const coordLow = `v${entry.v} l${visitMeta(entry.v).layer} e${entry.e}`
    const full = `${summaryLow} ${kwLow} ${domStr} ${coordLow}`
    if (!terms.every((t) => full.includes(t))) continue

    // Rank summary matches highest, then keyword/neuron matches, weighted by activation rate
    let score = entry.r * 2
    if (summaryLow.includes(q)) score += 10
    else if (terms.every((t) => summaryLow.includes(t))) score += 6
    if (kwLow.includes(q)) score += 4
    if (domStr === q) score += 3
    scored.push({ entry, score })
  }
  scored.sort((a, b) => b.score - a.score)
  return scored.slice(0, 80).map((x) => x.entry)
}

export function MoeExpertExplorer({
  index,
  visit,
  expert,
  visitDetail,
  visitLoading,
  visitError,
  onSelect,
}: MoeExpertExplorerProps) {
  const [query, setQuery] = useState('')
  const [metric, setMetric] = useState<ExpertMetricKey>('refusal_shifted')
  const [topN, setTopN] = useState<number>(12)
  const [previewOpen, setPreviewOpen] = useState(false)
  const listContainerRef = useRef<HTMLDivElement | null>(null)

  const metricSpec = METRIC_SPECS.find((m) => m.key === metric) ?? METRIC_SPECS[0]

  // HeadVis-style "Find Expert By Metric" grouped by visit
  const rankedByMetric = useMemo(() => {
    const scored: { entry: MoeExpertIndexEntry; score: number }[] = []
    for (const entry of index.experts_6144) {
      const sc = metricSpec.scoreOf(entry, visit)
      if (sc !== null && Number.isFinite(sc)) scored.push({ entry, score: sc })
    }
    scored.sort((a, b) => b.score - a.score)
    const slice = scored.slice(0, topN)
    const minScore = slice.length > 0 ? slice[slice.length - 1].score : 0
    const maxScore = slice.length > 0 ? slice[0].score : 1
    const grouped = new Map<number, { entry: MoeExpertIndexEntry; score: number }[]>()
    for (const item of slice) {
      const arr = grouped.get(item.entry.v) ?? []
      arr.push(item)
      grouped.set(item.entry.v, arr)
    }
    const rows = [...grouped.entries()].sort((a, b) => a[0] - b[0])
    return { rows, totalMatching: scored.length, minScore, maxScore }
  }, [index.experts_6144, metricSpec, topN, visit])

  // Global cross-visit search (when query non-empty) OR current-visit 128-expert list
  const isGlobalSearch = query.trim().length > 0
  const listEntries = useMemo(() => {
    if (isGlobalSearch) {
      return searchAll6144(index.experts_6144, index.corpus.domains, query)
    }
    const start = visit * 128
    return index.experts_6144.slice(start, start + 128).sort((a, b) => b.r - a.r)
  }, [index.corpus.domains, index.experts_6144, isGlobalSearch, query, visit])

  const maxRateInList = useMemo(
    () => Math.max(0.01, ...listEntries.map((e) => e.r)),
    [listEntries],
  )

  const selectedDetail = visitDetail?.experts[expert] ?? null

  // Keep the selected expert visible inside the left scrollable list (without hijacking page scroll)
  useEffect(() => {
    const container = listContainerRef.current
    if (!container) return
    const row = container.querySelector<HTMLElement>(`[data-expert-row="${visit}-${expert}"]`)
    if (!row) return
    const targetTop = Math.max(0, row.offsetTop - container.clientHeight / 2 + row.clientHeight / 2)
    container.scrollTo({ top: targetTop, behavior: 'smooth' })
  }, [visit, expert, isGlobalSearch])

  return (
    <section
      id="moe-explorer"
      aria-labelledby="explorer-heading"
      className="rounded-xl border border-slate-200 bg-white p-5 sm:p-6"
    >
      {/* Header */}
      <div className="flex flex-wrap items-start justify-between gap-4">
        <div className="max-w-2xl">
          <h2 id="explorer-heading" className="text-lg font-semibold tracking-[-0.015em] text-slate-900">
            MoE Expert Explorer
          </h2>
          <p className="mt-1 text-sm text-slate-600">
            Find experts by metric across all 48 visits, search any concept or triggering token globally, or inspect any expert card for Neuronpedia&apos;s feature dashboard.
          </p>
        </div>

        {/* All-48 Visit Selector */}
        <label className="flex items-center gap-2 text-xs text-slate-600">
          <span className="font-medium text-slate-700">Visit</span>
          <select
            aria-label="Select visit (0 to 47)"
            value={visit}
            onChange={(e) => onSelect(Number(e.target.value), expert)}
            className="num rounded-lg border border-slate-200 bg-slate-50 px-2.5 py-1.5 text-xs font-medium text-slate-900 focus:border-sky-600 focus:outline-none"
          >
            {VISIT_GROUPS.map((grp) => (
              <optgroup key={grp.label} label={grp.label}>
                {grp.visits.map((v) => (
                  <option key={v} value={v}>
                    {visitCoord(v)}
                  </option>
                ))}
              </optgroup>
            ))}
          </select>
        </label>
      </div>

      {/* HeadVis-style "Find Expert By Metric" panel */}
      <div className="mt-4 rounded-xl border border-slate-200 bg-slate-50/60 p-3.5">
        <div className="flex flex-wrap items-center justify-between gap-2">
          <div className="flex items-center gap-1.5 text-xs font-semibold text-slate-700">
            <SlidersHorizontal aria-hidden className="size-3.5 text-sky-700" />
            Find Expert By Metric
          </div>
          <div className="flex items-center gap-2 text-[11px] text-slate-500">
            <span>Show top:</span>
            {([12, 24, 48] as const).map((n) => (
              <button
                key={n}
                type="button"
                onClick={() => setTopN(n)}
                className={`num rounded px-2 py-0.5 text-[11px] transition-colors ${
                  topN === n ? 'bg-sky-700 font-semibold text-white' : 'bg-white text-slate-600 hover:bg-slate-200'
                }`}
              >
                {n}
              </button>
            ))}
            <span className="num text-slate-400">({rankedByMetric.totalMatching} eligible)</span>
          </div>
        </div>

        {/* 6 Metric pills */}
        <div role="tablist" aria-label="Find expert metric" className="mt-2.5 flex flex-wrap gap-1.5">
          {METRIC_SPECS.map((m) => (
            <button
              key={m.key}
              type="button"
              role="tab"
              aria-selected={metric === m.key}
              data-metric={m.key}
              onClick={() => setMetric(m.key)}
              className={`rounded-md px-2.5 py-1 text-xs transition-colors ${
                metric === m.key
                  ? 'bg-sky-700 font-semibold text-white'
                  : 'border border-slate-200 bg-white text-slate-600 hover:border-sky-200 hover:text-sky-800'
              }`}
            >
              {m.label}
            </button>
          ))}
        </div>

        <p className="mt-2 text-[11px] text-slate-500">{metricSpec.hint}</p>

        {/* Compact layer-grouped clickable pills (mirroring HeadVis grid) */}
        <div className="scroll-thin mt-2.5 max-h-[152px] space-y-1.5 overflow-y-auto rounded-lg border border-slate-200 bg-white p-2.5">
          {rankedByMetric.rows.map(([vNum, items]) => (
            <div key={vNum} className="flex items-start gap-2">
              <button
                type="button"
                onClick={() => onSelect(vNum, items[0].entry.e)}
                className="num w-20 shrink-0 pt-0.5 text-left text-[10px] font-bold text-slate-500 hover:text-sky-700"
              >
                V{vNum} · L{visitMeta(vNum).layer}
              </button>
              <div className="flex min-w-0 flex-1 flex-wrap gap-1">
                {items.map(({ entry, score }) => {
                  const isSel = entry.v === visit && entry.e === expert
                  const frac =
                    rankedByMetric.maxScore > rankedByMetric.minScore
                      ? (score - rankedByMetric.minScore) / (rankedByMetric.maxScore - rankedByMetric.minScore)
                      : 1
                  const alpha = 0.14 + frac * 0.36
                  return (
                    <button
                      key={`${entry.v}-${entry.e}`}
                      type="button"
                      onClick={() => onSelect(entry.v, entry.e)}
                      title={`${visitCoord(entry.v)} · E${entry.e}: ${entry.s} (${metricSpec.formatVal(score, entry)})`}
                      style={!isSel ? { backgroundColor: `rgba(2, 132, 199, ${alpha.toFixed(2)})` } : undefined}
                      className={`num inline-flex items-center gap-1 rounded border px-1.5 py-0.5 text-[11px] transition-colors ${
                        isSel
                          ? 'border-sky-800 bg-sky-700 font-semibold text-white'
                          : 'border-sky-200/80 font-medium text-sky-950 hover:border-sky-600'
                      }`}
                    >
                      <span>E{entry.e}</span>
                      <span className={`text-[10px] ${isSel ? 'text-sky-100' : 'text-sky-900/75'}`}>
                        {metricSpec.formatVal(score, entry)}
                      </span>
                    </button>
                  )
                })}
              </div>
            </div>
          ))}
        </div>
      </div>

      {/* Quick spotlights + Global Search */}
      <div className="mt-4 flex flex-wrap items-center justify-between gap-3">
        <div className="relative min-w-[260px] flex-1 sm:max-w-md">
          <Search aria-hidden className="pointer-events-none absolute top-1/2 left-2.5 size-3.5 -translate-y-1/2 text-slate-400" />
          <input
            type="search"
            value={query}
            onChange={(e) => setQuery(e.target.value)}
            placeholder="Search all 6,144 experts (e.g. primary key, coercion, E124, V35 E53)..."
            aria-label="Search all 6,144 expert-visits by concept, token, topic, or ID"
            className="w-full rounded-lg border border-slate-200 bg-slate-50 py-1.5 pr-8 pl-8 text-xs text-slate-900 placeholder:text-slate-400 focus:border-sky-600 focus:bg-white focus:outline-none"
          />
          {query ? (
            <button
              type="button"
              aria-label="Clear search"
              onClick={() => setQuery('')}
              className="absolute top-1/2 right-2 -translate-y-1/2 rounded p-0.5 text-slate-400 hover:text-slate-700"
            >
              <X className="size-3.5" />
            </button>
          ) : null}
        </div>

        <div className="flex flex-wrap items-center gap-1.5">
          <span className="text-[11px] font-medium text-slate-500">Examples:</span>
          {SPOTLIGHTS.map((item) => {
            const active = item.visit === visit && item.expert === expert
            return (
              <button
                key={item.label}
                type="button"
                onClick={() => {
                  setQuery('')
                  onSelect(item.visit, item.expert)
                }}
                className={`rounded-full border px-2.5 py-0.5 text-[11px] transition-colors ${
                  active
                    ? 'border-sky-300 bg-sky-50 font-medium text-sky-800'
                    : 'border-slate-200 bg-white text-slate-600 hover:border-sky-200 hover:text-sky-700'
                }`}
              >
                {item.label}
              </button>
            )
          })}
        </div>
      </div>

      {/* Master-Detail Split: Left List + Right Drop-in <MoeExpertCard /> */}
      <div className="mt-4 grid gap-4 lg:grid-cols-12">
        <div className="overflow-hidden rounded-lg border border-slate-200 lg:col-span-5">
          <div className="flex items-center justify-between border-b border-slate-200 bg-slate-50 px-3 py-2 text-[11px] font-medium text-slate-500">
            <span>
              {isGlobalSearch
                ? `${listEntries.length} global matches across all 48 visits`
                : `All 128 experts at ${visitCoord(visit)}`}
            </span>
            <span>Rate</span>
          </div>
          <div ref={listContainerRef} className="scroll-thin relative max-h-[540px] divide-y divide-slate-100 overflow-y-auto">
            {listEntries.length === 0 ? (
              <div className="p-6 text-center text-xs text-slate-500">
                No experts match &ldquo;{query}&rdquo;.
                <button
                  type="button"
                  onClick={() => setQuery('')}
                  className="ml-2 font-medium text-sky-700 hover:underline"
                >
                  Clear search
                </button>
              </div>
            ) : (
              listEntries.map((entry) => {
                const isSel = entry.v === visit && entry.e === expert
                const domKey = entry.d !== null ? index.corpus.domains[entry.d] : null
                return (
                  <button
                    key={`${entry.v}-${entry.e}`}
                    data-expert-row={`${entry.v}-${entry.e}`}
                    type="button"
                    onClick={() => onSelect(entry.v, entry.e)}
                    className={`flex w-full items-center gap-2.5 px-3 py-2 text-left transition-colors ${
                      isSel ? 'border-l-2 border-l-sky-600 bg-sky-50/90 pl-2.5' : 'hover:bg-slate-50'
                    }`}
                  >
                    <div className="w-14 shrink-0">
                      <div className={`num text-xs font-semibold ${isSel ? 'text-sky-800' : 'text-slate-900'}`}>
                        E{entry.e}
                      </div>
                      {isSel ? (
                        <div className="text-[9px] font-semibold tracking-wide text-sky-700 uppercase">Selected</div>
                      ) : isGlobalSearch ? (
                        <div className="num text-[10px] text-slate-400">V{entry.v}</div>
                      ) : null}
                    </div>
                    <div className="min-w-0 flex-1">
                      <p className="truncate text-xs font-medium text-slate-800" title={entry.s}>
                        {entry.s}
                      </p>
                      <div className="mt-0.5 flex items-center gap-2 text-[10px] text-slate-500">
                        {domKey ? (
                          <span className="inline-flex items-center gap-1">
                            <span
                              className="size-1.5 rounded-full"
                              style={{ backgroundColor: DOMAIN_COLORS[domKey] ?? '#64748b' }}
                            />
                            {domainLabel(domKey)}
                          </span>
                        ) : (
                          <span className="text-slate-400">Inactive in sample</span>
                        )}
                        {entry.rc === 1 && Math.abs(entry.rd) >= 0.8 ? (
                          <span className="rounded bg-rose-50 px-1 text-rose-700">Refusal {fmtSigned(entry.rd, 1)}</span>
                        ) : null}
                      </div>
                    </div>
                    <div className="flex w-16 shrink-0 flex-col items-end gap-1">
                      <span className="num text-[11px] font-medium text-slate-800">{fmtPct(entry.r, 1)}</span>
                      <div className="h-1 w-full overflow-hidden rounded-full bg-slate-100">
                        <div
                          className="h-full rounded-full bg-slate-700"
                          style={{ width: `${Math.min(100, (entry.r / maxRateInList) * 100)}%` }}
                        />
                      </div>
                    </div>
                  </button>
                )
              })
            )}
          </div>
        </div>

        {/* Right detail column: Drop-in <MoeExpertCard /> */}
        <div className="lg:col-span-7">
          <MoeExpertCard
            visit={visit}
            expert={expert}
            detail={selectedDetail}
            loading={visitLoading}
            error={visitError}
            onSelectVisit={(nextV) => onSelect(nextV, expert)}
            onSelectExpert={(nextV, nextE) => onSelect(nextV, nextE)}
            onOpenDashboardPreview={() => setPreviewOpen(true)}
          />
        </div>
      </div>

      {/* Neuronpedia feature-dashboard.tsx:402 drop-in preview modal */}
      <FeatureDashboardPreview
        open={previewOpen}
        onClose={() => setPreviewOpen(false)}
        visit={visit}
        expert={expert}
        detail={selectedDetail}
        loading={visitLoading}
        onSelectVisit={(nextV) => onSelect(nextV, expert)}
        onSelectExpert={(nextV, nextE) => onSelect(nextV, nextE)}
      />
    </section>
  )
}
