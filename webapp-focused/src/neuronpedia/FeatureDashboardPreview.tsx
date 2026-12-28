// Native <dialog> modal demonstrating the exact drop-in placement of <MoeExpertCard />
// inside upstream hijohnnylin/neuronpedia's feature-dashboard.tsx:402
// ({/* === MIXTURE OF EXPERTS */} slot directly above ExplanationsPane).

import { ArrowUpRight, ChevronLeft, ChevronRight, X } from 'lucide-react'
import { useEffect, useRef } from 'react'
import { coreVisitsOf, EXPERT_WIDTH, fmtNum, neuronpediaFeatureUrl, visitMeta } from './format'
import { MoeExpertCard } from './MoeExpertCard'
import type { MoeExpertDetail } from './types'

export interface FeatureDashboardPreviewProps {
  open: boolean
  onClose: () => void
  visit: number
  expert: number
  detail: MoeExpertDetail | null
  loading: boolean
  onSelectVisit: (visit: number) => void
  onSelectExpert: (visit: number, expert: number) => void
}

export function FeatureDashboardPreview({
  open,
  onClose,
  visit,
  expert,
  detail,
  loading,
  onSelectVisit,
  onSelectExpert,
}: FeatureDashboardPreviewProps) {
  const dialogRef = useRef<HTMLDialogElement>(null)

  useEffect(() => {
    const el = dialogRef.current
    if (!el) return
    if (open && !el.open) el.showModal()
    else if (!open && el.open) el.close()
  }, [open])

  const meta = visitMeta(visit)
  const passVisits = meta.isCore ? coreVisitsOf(meta.layer) : null
  const prevVisit = passVisits ? (meta.passNum === 2 ? passVisits[0] : meta.passNum === 3 ? passVisits[1] : null) : null
  const nextVisit = passVisits ? (meta.passNum === 1 ? passVisits[1] : meta.passNum === 2 ? passVisits[2] : null) : null

  const spotlightUnit = detail?.top_pos[0]?.unit ?? 773
  const flatIndex = expert * EXPERT_WIDTH + spotlightUnit
  const liveUrl = neuronpediaFeatureUrl(visit, flatIndex)

  return (
    <dialog
      ref={dialogRef}
      aria-labelledby="np-preview-title"
      onCancel={(e) => {
        e.preventDefault()
        onClose()
      }}
      onClick={(e) => {
        if (e.target === dialogRef.current) onClose()
      }}
      className="m-auto max-h-[90vh] w-[min(1120px,95vw)] overflow-hidden rounded-xl border border-slate-200 bg-slate-50 p-0 text-slate-900 shadow-2xl backdrop:bg-slate-900/40"
    >
      {/* Dialog header */}
      <div className="flex items-center justify-between border-b border-slate-200 bg-white px-5 py-3">
        <div>
          <h2 id="np-preview-title" className="text-sm font-semibold text-slate-900">
            Neuronpedia Feature Dashboard Integration Preview
          </h2>
          <p className="text-xs text-slate-500">
            Live drop-in for <code className="num rounded bg-slate-100 px-1 py-0.5 text-[11px]">feature-dashboard.tsx:402</code>{' '}
            directly above Explanations (zero backend or GPU changes required).
          </p>
        </div>
        <button
          type="button"
          onClick={onClose}
          aria-label="Close preview"
          className="rounded-md p-1.5 text-slate-500 hover:bg-slate-100 hover:text-slate-900"
        >
          <X className="size-4" />
        </button>
      </div>

      {/* Simulated Neuronpedia Feature Page (rendered only while dialog is open) */}
      {open ? (
        <div className="scroll-thin max-h-[calc(90vh-64px)] overflow-y-auto p-4 sm:p-5">
        {/* Breadcrumb + FeatureSelector strip matching upstream Neuronpedia */}
        <div className="rounded-lg border border-slate-200 bg-white px-4 py-3">
          <div className="flex flex-wrap items-center justify-between gap-2 text-xs text-slate-500">
            <div className="flex flex-wrap items-center gap-1.5">
              <span>Looped Transformers</span>
              <span>/</span>
              <span>Inkling 2 Mini</span>
              <span>/</span>
              <span className="font-medium text-slate-700">Layer {visit}</span>
              <span>/</span>
              <span className="num font-semibold text-slate-900">{flatIndex}</span>
            </div>
            <a
              href={liveUrl}
              target="_blank"
              rel="noopener noreferrer"
              className="inline-flex items-center gap-1 font-medium text-sky-700 hover:underline"
            >
              Open real page on neuronpedia.org
              <ArrowUpRight aria-hidden className="size-3.5" />
            </a>
          </div>

          <div className="mt-2.5 flex flex-wrap items-center justify-between gap-3 border-t border-slate-100 pt-2.5">
            <div className="flex flex-wrap items-center gap-2 text-xs">
              <span className="num rounded bg-slate-100 px-2 py-1 font-semibold text-slate-800">
                Layer {visit} ({meta.isCore ? `Weights L${meta.layer}, pass ${meta.passNum} of 3` : `${meta.stageName}, L${meta.layer}`})
              </span>
              <span className="num rounded bg-sky-50 px-2 py-1 font-semibold text-sky-800">
                Expert {expert} · Unit {spotlightUnit}
              </span>
            </div>

            {meta.isCore ? (
              <div className="flex items-center gap-1.5 text-xs">
                <span className="text-[11px] font-medium text-slate-400">Skip Loop:</span>
                <button
                  type="button"
                  disabled={prevVisit === null}
                  onClick={() => prevVisit !== null && onSelectVisit(prevVisit)}
                  className={`num inline-flex items-center gap-0.5 rounded border px-2 py-1 text-[11px] ${
                    prevVisit !== null
                      ? 'border-slate-200 bg-white text-slate-700 hover:border-sky-300 hover:text-sky-700'
                      : 'cursor-not-allowed border-slate-100 bg-slate-50 text-slate-300'
                  }`}
                >
                  <ChevronLeft aria-hidden className="size-3" />
                  {prevVisit !== null ? `Layer ${prevVisit}` : 'Start'}
                </button>
                <button
                  type="button"
                  disabled={nextVisit === null}
                  onClick={() => nextVisit !== null && onSelectVisit(nextVisit)}
                  className={`num inline-flex items-center gap-0.5 rounded border px-2 py-1 text-[11px] ${
                    nextVisit !== null
                      ? 'border-slate-200 bg-white text-slate-700 hover:border-sky-300 hover:text-sky-700'
                      : 'cursor-not-allowed border-slate-100 bg-slate-50 text-slate-300'
                  }`}
                >
                  {nextVisit !== null ? `Layer ${nextVisit}` : 'End'}
                  <ChevronRight aria-hidden className="size-3" />
                </button>
              </div>
            ) : null}
          </div>
        </div>

        {/* Exact Neuronpedia 1/3 Left Pane + 2/3 Right Pane layout */}
        <div className="mt-3 grid gap-3 lg:grid-cols-12">
          {/* Left 1/3 pane: MIXTURE OF EXPERTS slot -> EXPLANATIONS */}
          <div className="space-y-3 lg:col-span-5">
            <div>
              <div className="mb-1 flex items-center justify-between px-1">
                <span className="text-[10px] font-bold tracking-wider text-sky-700 uppercase">
                  New Slot: Mixture of Experts (feature-dashboard.tsx:402)
                </span>
              </div>
              <MoeExpertCard
                visit={visit}
                expert={expert}
                detail={detail}
                loading={loading}
                highlightUnit={spotlightUnit}
                compact
                onSelectVisit={onSelectVisit}
                onSelectExpert={onSelectExpert}
              />
            </div>

            {/* Existing Neuronpedia Explanations pane below */}
            <div className="rounded-lg border border-slate-200 bg-white p-3.5 opacity-80">
              <div className="text-[11px] font-semibold tracking-wide text-slate-400 uppercase">
                Existing Pane: Explanations
              </div>
              {detail?.top_pos[0] ? (
                <div className="mt-2 flex items-center justify-between gap-2 rounded bg-slate-50 px-2.5 py-2 text-xs">
                  <span className="font-medium text-slate-800">{detail.top_pos[0].description}</span>
                  <span className="num rounded bg-emerald-100 px-1.5 py-0.5 text-[10px] font-semibold text-emerald-800">
                    {fmtNum(detail.top_pos[0].jev_score, 2)}
                  </span>
                </div>
              ) : (
                <p className="mt-2 text-xs text-slate-400">No scored explanation on this visit.</p>
              )}
            </div>
          </div>

          {/* Right 2/3 pane: Existing Neuronpedia Activations List */}
          <div className="rounded-lg border border-slate-200 bg-white p-4 lg:col-span-7">
            <div className="flex items-center justify-between border-b border-slate-200 pb-2.5">
              <span className="text-xs font-semibold text-slate-700">
                Existing Pane: Top Activations &amp; Logits (Neuronpedia Native)
              </span>
              <span className="num text-[11px] text-slate-400">
                inkling-2-mini/{visit}/{flatIndex}
              </span>
            </div>
            <p className="mt-3 text-xs leading-relaxed text-slate-600">
              In production Neuronpedia, this right pane renders the neuron&apos;s top positive and negative activation
              snippets, activation histogram, and live steering test box unchanged. The new{' '}
              <code className="num rounded bg-slate-100 px-1 py-0.5 text-[11px]">&lt;MoeExpertCard /&gt;</code> sits in
              the left column directly above <strong className="text-slate-800">Explanations</strong>, loading a single
              ~80 KB gzip static JSON file per visit (<code className="num rounded bg-slate-100 px-1 py-0.5 text-[11px]">visits/v{String(visit).padStart(2, '0')}.json</code>)
              with zero GPU or database queries.
            </p>
            <div className="mt-4 rounded-lg border border-dashed border-slate-200 bg-slate-50 p-4 text-xs text-slate-600">
              <div className="font-semibold text-slate-800">What this adds to every Inkling 2 Mini neuron page:</div>
              <ul className="mt-2 list-disc space-y-1.5 pl-4">
                <li>Shows whether the neuron&apos;s parent expert fires broadly (universal hub) or narrowly on one topic.</li>
                <li>Exposes Pass 1, Pass 2, and Pass 3 routing shares and lets researchers jump directly across passes.</li>
                <li>Lists the cleanest input words, next predicted words, co-firing peers, and cross-pass handoffs.</li>
                <li>Highlights sibling top-scoring neurons inside the same 1,152-unit expert.</li>
              </ul>
            </div>
          </div>
        </div>
      </div>
      ) : null}
    </dialog>
  )
}
