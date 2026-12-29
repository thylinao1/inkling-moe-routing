import { ArrowUpRight, X } from 'lucide-react'
import { useEffect, useRef } from 'react'
import { fmtNum, fmtPct } from '../lib/data'
import type { LoopOverview, ParityControls } from '../lib/types'

interface NotesDrawerProps {
  open: boolean
  onClose: () => void
  parity: ParityControls
  overview: LoopOverview
  fullDashboardUrl?: string
}

export function NotesDrawer({ open, onClose, parity, overview, fullDashboardUrl }: NotesDrawerProps) {
  const dialogRef = useRef<HTMLDialogElement>(null)

  useEffect(() => {
    const el = dialogRef.current
    if (!el) return
    if (open && !el.open) el.showModal()
    else if (!open && el.open) el.close()
  }, [open])

  const closure = parity.part0_smoke_and_closure.closure_summary
  const gpu = parity.nvfp4_h100_vs_l4_parity
  const bf16 = parity.nvfp4_vs_eager_bf16_parity
  const companionUrl = fullDashboardUrl ?? (import.meta.env.VITE_FULL_DASHBOARD_URL as string | undefined)

  return (
    <dialog
      ref={dialogRef}
      aria-labelledby="notes-drawer-title"
      onCancel={(e) => {
        e.preventDefault()
        onClose()
      }}
      onClick={(e) => {
        if (e.target === dialogRef.current) onClose()
      }}
      className="my-0 mr-0 ml-auto h-full max-h-none w-full max-w-md border-l border-slate-200 bg-white p-0 text-slate-900 shadow-xl backdrop:bg-slate-900/25"
    >
      <div className="scroll-thin flex h-full flex-col overflow-y-auto">
        <div className="sticky top-0 flex items-center justify-between border-b border-slate-200 bg-white px-5 py-3.5">
          <div>
            <h2 id="notes-drawer-title" className="text-sm font-semibold text-slate-900">
              Notes &amp; Checks
            </h2>
            <p className="text-xs text-slate-500">How these numbers were verified and key caveats.</p>
          </div>
          <button
            type="button"
            onClick={onClose}
            aria-label="Close notes"
            className="rounded-md p-1.5 text-slate-500 hover:bg-slate-100 hover:text-slate-900"
          >
            <X className="size-4" />
          </button>
        </div>

        <div className="space-y-5 p-5 text-xs leading-relaxed text-slate-600">
          <div>
            <h3 className="text-xs font-semibold text-slate-900">Exact router formula</h3>
            <p className="mt-1">
              Checked against model outputs across all 48 visits ({fmtPct(closure.mean_exact_top8_sigmoid_plus_bias, 1)} exact top-8 match):
            </p>
            <pre className="num mt-2 overflow-x-auto rounded-lg bg-slate-50 p-2.5 text-[11px] text-slate-800">
              top-8 = top-k( sigmoid(router_logits) + gate.bias )
            </pre>
          </div>

          <div>
            <h3 className="text-xs font-semibold text-slate-900">Hardware &amp; precision checks</h3>
            <ul className="mt-1.5 space-y-1.5">
              <li>
                <strong className="text-slate-800">Cross-GPU check (H100 vs. L4):</strong> On {gpu.n_prompts} shared prompts, router score cosine is{' '}
                <span className="num font-medium text-slate-800">{fmtNum(gpu.overall.mean_48v_rl_cos, 6)}</span> and top-8 overlap is{' '}
                <span className="num font-medium text-slate-800">{fmtNum(gpu.overall.mean_48v_top8_overlap, 4)}</span>.
              </li>
              <li>
                <strong className="text-slate-800">Full-precision bf16 check (vLLM NVFP4 vs. eager bf16):</strong>{' '}
                {bf16?.overall ? (
                  <>
                    On {bf16.n_prompts ?? gpu.n_prompts} shared prompts, router score cosine is{' '}
                    <span className="num font-medium text-slate-800">{fmtNum(bf16.overall.mean_48v_rl_cos, 6)}</span>, top-8 overlap is{' '}
                    <span className="num font-medium text-slate-800">{fmtNum(bf16.overall.mean_48v_top8_overlap, 4)}</span>, and top-1 match is{' '}
                    <span className="num font-medium text-slate-800">{fmtNum(bf16.overall.mean_48v_top1_match, 4)}</span>
                    {bf16.headline_loop_metric_sensitivity?.p12_jacc ? (
                      <>
                        {' '}
                        (loop Pass 1 to Pass 2 overlap differs by{' '}
                        <span className="num font-medium text-slate-800">
                          {fmtNum(bf16.headline_loop_metric_sensitivity.p12_jacc.abs_diff, 4)}
                        </span>
                        ).
                      </>
                    ) : (
                      '.'
                    )}
                  </>
                ) : (
                  'Queued (not yet run).'
                )}
              </li>
            </ul>
          </div>

          <div>
            <h3 className="text-xs font-semibold text-slate-900">Key caveats</h3>
            <ol className="mt-1.5 list-decimal space-y-2 pl-4">
              <li>
                <strong className="text-slate-800">Masking did not remove refusal:</strong> Blocking the top 16 refusal-linked experts produced 0/24 compliance flips, showing refusal is backed up outside those experts.
              </li>
              <li>
                <strong className="text-slate-800">Correlation only on explanation scores:</strong> Focused routing tracks higher Neuronpedia explanation scores (rho −0.69 in the loop), without proving causation.
              </li>
              <li>
                <strong className="text-slate-800">Modest prompt sample:</strong> General routing metrics come from {overview.corpus.n_prompts} prompts ({overview.corpus.total_tokens.toLocaleString()} tokens) across {overview.corpus.strata.length} topics, with expert theme coherence measured at 16 anchor visits and top triggering words measured across 219 frequent non-template tokens.
              </li>
              <li>
                <strong className="text-slate-800">4-bit checkpoint:</strong>{' '}
                {bf16?.overall
                  ? `Full ${overview.corpus.n_prompts}-prompt routing uses the official 4-bit (NVFP4) checkpoint, verified against dequantized eager bf16 on ${bf16.n_prompts ?? 20} shared prompts (${fmtNum(bf16.overall.mean_48v_rl_cos, 4)} router score cosine, ${fmtPct(bf16.overall.mean_48v_top8_overlap, 1)} top-8 overlap).`
                  : 'Measured routing uses the 4-bit (NVFP4) checkpoint until the full-precision bf16 check finishes.'}
              </li>
            </ol>
          </div>

          {companionUrl ? (
            <div className="border-t border-slate-200 pt-4">
              <a
                href={companionUrl}
                target="_blank"
                rel="noopener noreferrer"
                className="inline-flex items-center gap-1 font-medium text-sky-700 hover:underline"
              >
                Open full research dashboard (all tables &amp; statistical controls)
                <ArrowUpRight className="size-3.5" />
              </a>
            </div>
          ) : null}
        </div>
      </div>
    </dialog>
  )
}
