import { ArrowUpRight, Info } from 'lucide-react'
import { useEffect, useState } from 'react'
import { NotesDrawer } from './components/NotesDrawer'
import { RefusalTestCard } from './components/RefusalTestCard'
import { WordRoutingCard } from './components/WordRoutingCard'
import { neuronpediaModelUrl, useAppData } from './lib/data'
import {
  LoopedDiagramWithRouting,
  MoeExpertExplorer,
  useMoeIndex,
  useMoeVisitDetail,
} from './neuronpedia'

const MOE_DATA_BASE = './data/moe'

const SECTIONS = [
  { id: 'looped-diagram', label: '48-Layer Looped Diagram' },
  { id: 'moe-explorer', label: 'MoE Expert Explorer' },
  { id: 'word-routing', label: 'Word-by-Word Routing' },
  { id: 'refusal-test', label: 'Refusal Masking Test' },
] as const

export default function App() {
  const { data, error } = useAppData()
  const { index: moeIndex, error: moeIndexError } = useMoeIndex(MOE_DATA_BASE)
  const [visit, setVisit] = useState(35)
  const [expert, setExpert] = useState(53)
  const [activeSection, setActiveSection] = useState<string>(SECTIONS[0].id)
  const [notesOpen, setNotesOpen] = useState(false)

  const {
    detail: visitDetail,
    loading: visitLoading,
    error: visitError,
  } = useMoeVisitDetail(moeIndex ? MOE_DATA_BASE : null, visit)

  useEffect(() => {
    const elements = SECTIONS.map((s) => document.getElementById(s.id)).filter((el): el is HTMLElement => el !== null)
    if (elements.length === 0) return
    const observer = new IntersectionObserver(
      (entries) => {
        const visible = entries.filter((e) => e.isIntersecting).sort((a, b) => b.intersectionRatio - a.intersectionRatio)
        if (visible[0]?.target.id) setActiveSection(visible[0].target.id)
      },
      { rootMargin: '-15% 0px -65% 0px', threshold: [0, 0.25, 0.5] },
    )
    elements.forEach((el) => observer.observe(el))
    return () => observer.disconnect()
  }, [data, moeIndex])

  const selectVisitFromDiagram = (nextVisit: number) => {
    setVisit(nextVisit)
    if (moeIndex) {
      const topE = moeIndex.visits_48[nextVisit]?.top_expert.expert
      if (typeof topE === 'number') setExpert(topE)
    }
    document.getElementById('moe-explorer')?.scrollIntoView({ behavior: 'smooth', block: 'start' })
  }

  const jumpToExpert = (nextVisit: number, nextExpert: number) => {
    setVisit(nextVisit)
    setExpert(nextExpert)
    document.getElementById('moe-explorer')?.scrollIntoView({ behavior: 'smooth', block: 'start' })
  }

  const combinedError = error ?? moeIndexError

  return (
    <div className="min-h-screen bg-slate-50">
      {/* Compact single-row Neuronpedia-style header */}
      <header className="sticky top-0 z-30 border-b border-slate-200 bg-white">
        <div className="mx-auto flex h-12 max-w-[1260px] items-center justify-between gap-4 px-4 sm:px-6">
          <a href="#top" className="flex items-center gap-2 text-sm font-semibold text-slate-900">
            <span className="inline-flex size-6 items-center justify-center rounded-md bg-sky-700 text-[11px] font-bold text-white">
              MoE
            </span>
            <span>Inkling 2 Mini</span>
            <span className="hidden font-normal text-slate-400 sm:inline">·</span>
            <span className="hidden font-normal text-slate-500 sm:inline">Mixture of Experts</span>
          </a>

          <div className="flex items-center gap-2">
            <button
              type="button"
              onClick={() => setNotesOpen(true)}
              className="inline-flex items-center gap-1.5 rounded-full bg-slate-100 px-3 py-1 text-xs font-medium text-slate-700 hover:bg-slate-200"
            >
              <Info aria-hidden className="size-3.5 text-slate-500" />
              Notes &amp; Checks
            </button>
            <a
              href={neuronpediaModelUrl()}
              target="_blank"
              rel="noopener noreferrer"
              className="inline-flex items-center gap-0.5 rounded-full bg-sky-50 px-3 py-1 text-xs font-medium text-sky-800 hover:bg-sky-100"
            >
              Neuronpedia
              <ArrowUpRight aria-hidden className="size-3.5 opacity-70" />
            </a>
          </div>
        </div>
      </header>

      <div id="top" className="mx-auto max-w-[1260px] px-4 py-6 sm:px-6">
        <div className="lg:pl-[204px]">
          <div className="max-w-[1000px]">
            <div className="flex flex-wrap items-baseline justify-between gap-3">
              <h1 className="text-2xl font-semibold tracking-[-0.02em] text-slate-900">
                Mixture of Experts: Inkling 2 Mini
              </h1>
              <span className="rounded-full bg-sky-50 px-2.5 py-0.5 text-[11px] font-semibold tracking-wide text-sky-700 uppercase">
                Static Zero-GPU Neuronpedia Module
              </span>
            </div>
            <p className="mt-1.5 text-sm leading-relaxed text-slate-600">
              Neuronpedia hosts all 7.08M neurons of Inkling 2 Mini across 48 unrolled visits, and this feature also adds important insight into which experts the router activates. These static JSON modules add a routing overlay to the 48-layer looped diagram, a HeadVis-style explorer across all 6,144 expert-visits, and a drop-in expert card for every neuron dashboard.
            </p>
            <div className="mt-3 flex flex-wrap gap-2 text-xs text-slate-600">
              <span className="num rounded-md border border-slate-200 bg-white px-2.5 py-1">24 layers → 48 visits (3 loop passes)</span>
              <span className="num rounded-md border border-slate-200 bg-white px-2.5 py-1">128 experts · top-8 per token · 6,144 expert-visits</span>
              <span className="num rounded-md border border-slate-200 bg-white px-2.5 py-1">
                <strong className="font-semibold text-slate-800">V</strong> = visit (0 to 47) ·{' '}
                <strong className="font-semibold text-slate-800">L</strong> = physical layer (0 to 23) ·{' '}
                <strong className="font-semibold text-slate-800">P</strong> = loop pass (1 to 3) ·{' '}
                <strong className="font-semibold text-slate-800">E</strong> = expert (0 to 127)
              </span>
            </div>
            <p className="mt-2 text-xs text-slate-500">
              Each token passes through 6 start layers, repeats the 12 middle layers 3 times, and finishes with 6 end layers (48 steps total). Each step is called a visit.
            </p>
          </div>
        </div>

        {/* Left TOC rail + Single-column stack */}
        <div className="mt-6 flex items-start gap-6">
          <aside className="sticky top-18 hidden w-[180px] shrink-0 lg:block">
            <nav aria-label="On this page" className="space-y-1">
              {SECTIONS.map((s) => {
                const active = activeSection === s.id
                return (
                  <a
                    key={s.id}
                    href={`#${s.id}`}
                    className={`block rounded-full px-3 py-1.5 text-xs transition-colors ${
                      active
                        ? 'bg-sky-100 font-semibold text-sky-800'
                        : 'text-slate-600 hover:bg-slate-200/60 hover:text-slate-900'
                    }`}
                  >
                    {s.label}
                  </a>
                )
              })}
            </nav>
          </aside>

          <main className="min-w-0 max-w-[1000px] flex-1 space-y-6 pb-16">
            {combinedError ? (
              <div className="rounded-xl border border-rose-200 bg-rose-50 p-5 text-sm text-rose-800">{combinedError}</div>
            ) : !data || !moeIndex ? (
              <div className="space-y-5">
                {[0, 1, 2].map((i) => (
                  <div key={i} className="h-64 animate-pulse rounded-xl border border-slate-200 bg-white" />
                ))}
              </div>
            ) : (
              <>
                <LoopedDiagramWithRouting
                  visits={moeIndex.visits_48}
                  selectedVisit={visit}
                  onSelectVisit={selectVisitFromDiagram}
                />
                <MoeExpertExplorer
                  index={moeIndex}
                  visit={visit}
                  expert={expert}
                  visitDetail={visitDetail}
                  visitLoading={visitLoading}
                  visitError={visitError}
                  onSelect={(v, e) => {
                    setVisit(v)
                    setExpert(e)
                  }}
                />
                <WordRoutingCard traces={data.traces} moeIndex={moeIndex} onJumpToExpert={jumpToExpert} />
                <RefusalTestCard refusal={data.refusal} onJumpToExpert={jumpToExpert} />
              </>
            )}
          </main>
        </div>
      </div>

      {data ? (
        <NotesDrawer open={notesOpen} onClose={() => setNotesOpen(false)} parity={data.parity} overview={data.overview} />
      ) : null}
    </div>
  )
}
