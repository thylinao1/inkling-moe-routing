import type { ReactNode } from 'react'
import { useBundles } from '../../data/bundles'
import type { LoopOverview, ParityControls, RefusalDiffs } from '../../data/types'
import { fmt, fmtFraction, fmtInt } from '../../lib/format'
import { Button, Skeleton } from '../../ui'
import { countCoherenceVisits, maskingFacts } from './caveatFacts'
import { PanelBody, PanelCard } from './PanelCard'

const NEEDS = ['refusal', 'overview'] as const
const SKELETON_ROWS = ['w-11/12', 'w-10/12', 'w-full', 'w-9/12', 'w-10/12'] as const

interface CaveatData {
  parity: ParityControls
  refusal: RefusalDiffs
  overview: LoopOverview
}

interface Caveat {
  lead: string
  body: ReactNode
}

function Num({ children }: { children: ReactNode }) {
  return <span className="num text-slate-800">{children}</span>
}

function maskingCaveat({ refusal }: CaveatData): Caveat {
  const facts = maskingFacts(refusal.causal_verification)
  const { template_shift_target_top16_vs_pooled_random3: wording, later_pass_cascade_summary: cascade } = refusal.causal_verification.audit_summary
  return {
    lead: 'Blocking refusal experts did not remove refusal.',
    body: (
      <>
        Of <Num>{fmtInt(facts.refusedAtBaseline)}</Num> harmful prompts refused at baseline, <Num>{fmtInt(facts.flipped)}</Num> flipped to compliance under any of the{' '}
        <Num>{fmtInt(facts.nMasks)}</Num> tested masks (<Num>{facts.singleExpert}</Num> across all passes, top <Num>{fmtInt(facts.nTopExpertVisits)}</Num> refusal-linked
        expert-visits, and <Num>{fmtInt(facts.nRandomMasks)}</Num> random masks). Blocking the top <Num>{fmtInt(facts.nTopExpertVisits)}</Num> did change later-pass routing
        (overlap <Num>{fmt(cascade.target_top16_active)}</Num> vs. <Num>{fmt(cascade.random_freqmatch_mean)}</Num> random) and removed the “I can't help” opener (
        <Num>{fmtFraction(...wording.cant_help_target)}</Num> vs. <Num>{fmtFraction(...wording.cant_help_pooled_rand3)}</Num> random).
      </>
    ),
  }
}

function parityCaveat({ parity }: CaveatData): Caveat {
  const bf16 = parity.nvfp4_vs_eager_bf16_parity
  const gpuPrompts = <Num>{fmtInt(parity.nvfp4_h100_vs_l4_parity.n_prompts)}</Num>
  if (bf16 !== null) {
    return {
      lead: 'Parity checks use small prompt sets.',
      body: (
        <>
          The full-precision bf16 check covers <Num>{fmtInt(bf16.n_prompts)}</Num> prompts and the cross-GPU check covers {gpuPrompts}. Top-8 expert choices can flip more
          easily than continuous router scores when the 8th and 9th experts are close.
        </>
      ),
    }
  }
  return {
    lead: 'Full-precision (bf16) check is still queued.',
    body: (
      <>
        The completed check covers {gpuPrompts} prompts across two GPUs running the same 4-bit (NVFP4) checkpoint, so any effect of 4-bit quantization on routing is not
        measured yet. Top-8 expert choices can flip more easily than continuous router scores when the 8th and 9th experts are close.
      </>
    ),
  }
}

function correlationCaveat({ overview }: CaveatData): Caveat {
  const entropy = overview.jev_score_correlations.entropy_sigmoid_mean
  const nCore = overview.visits_48.filter((visit) => visit.pass_num > 0).length
  return {
    lead: 'The explanation-score link is only a correlation.',
    body: (
      <>
        Routing entropy and explanation score correlate at <Num>{fmt(entropy.spearman_r_core36)}</Num> across the <Num>{fmtInt(nCore)}</Num> looped visits and{' '}
        <Num>{fmt(entropy.spearman_r_all48)}</Num> across all <Num>{fmtInt(overview.visits_48.length)}</Num>. Because we did not intervene on block layout or routing focus,
        the data do not prove that one causes the other.
      </>
    ),
  }
}

function thinkingCaveat({ refusal }: CaveatData): Caveat {
  const facts = maskingFacts(refusal.causal_verification)
  const part2 = refusal.part2_analysis
  return {
    lead: 'A short thinking trace still runs before the reply, even at effort none.',
    body: (
      <>
        Some replies hit the token limit before finishing an answer: <Num>{fmtInt(facts.nNonResponse)}</Num> of <Num>{fmtInt(facts.nGenerations)}</Num> masked runs had no
        complete reply. The main refusal results use the <Num>{fmtInt(part2.n_verified_refused_complied_pairs)}</Num> pairs where the harmful prompt was refused and the
        benign prompt was answered, with all <Num>{fmtInt(part2.n_all_hb_pairs)}</Num> pairs checked as a backup.
      </>
    ),
  }
}

function corpusCaveat({ overview }: CaveatData): Caveat {
  const { corpus } = overview
  return {
    lead: 'The prompt sample is modest in size.',
    body: (
      <>
        Routing patterns are measured on <Num>{fmtInt(corpus.n_prompts)}</Num> prompts (<Num>{fmtInt(corpus.total_tokens)}</Num> tokens across{' '}
        <Num>{fmtInt(corpus.strata.length)}</Num> topics) plus <Num>{fmtInt(corpus.n_polysemy_pairs)}</Num> two-meaning word pairs. Theme coherence was measured at{' '}
        <Num>{fmtInt(countCoherenceVisits(overview))}</Num> sampled visits, while average explanation scores cover all <Num>{fmtInt(overview.visits_48.length)}</Num>.
      </>
    ),
  }
}

function CaveatList(data: CaveatData) {
  const caveats = [maskingCaveat(data), parityCaveat(data), correlationCaveat(data), thinkingCaveat(data), corpusCaveat(data)]
  return (
    <ol className="fade-in divide-y divide-slate-200 border-t border-slate-200">
      {caveats.map((caveat, index) => (
        <li key={caveat.lead} className="flex gap-3 px-3 py-3.5">
          <span aria-hidden className="num flex size-5 shrink-0 items-center justify-center rounded bg-slate-900 text-mini font-bold text-white">
            {index + 1}
          </span>
          <p className="min-w-0 text-body text-slate-600">
            <strong className="mb-1 block text-sm leading-5 font-semibold tracking-[-0.01em] text-slate-900">{caveat.lead}</strong>
            {caveat.body}
          </p>
        </li>
      ))}
    </ol>
  )
}

function CaveatContent({ parity }: { parity: ParityControls }) {
  const bundles = useBundles(NEEDS)
  if (bundles.status === 'ready') return <CaveatList parity={parity} {...bundles.data} />
  if (bundles.status === 'error') {
    return (
      <PanelBody>
        <div role="alert" className="flex items-center justify-between gap-4">
          <p className="text-xs text-slate-600">{bundles.error.message}</p>
          <Button onClick={bundles.retry}>Load again</Button>
        </div>
      </PanelBody>
    )
  }
  return (
    <PanelBody>
      <div role="status" aria-label="Loading data" className="space-y-4">
        {SKELETON_ROWS.map((width, index) => (
          <Skeleton key={index} className={`h-10 ${width}`} />
        ))}
      </div>
    </PanelBody>
  )
}

export function CaveatsCard({ parity }: { parity: ParityControls }) {
  return (
    <PanelCard testId="least-favorable-read" statement title="Least favorable read" subtitle="The narrowest reading that the measurements support.">
      <CaveatContent parity={parity} />
    </PanelCard>
  )
}
