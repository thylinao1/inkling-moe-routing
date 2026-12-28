import type { ReactNode } from 'react'
import { cx } from './cx'
import { Swap } from './Swap'
import { Tooltip } from './Tooltip'

export const GLOSSARY = {
  visit:
    'One step in the unrolled 48-step network. The 12 middle physical layers each run 3 times (Passes 1, 2, and 3), so 24 physical layers produce 48 visits.',
  jaccard:
    'Share of the 8 chosen experts that match between two passes (shared divided by unique). 1.0 means the exact same 8 experts fired; 0.0 means all 8 changed. Random tokens from different prompts average 0.08.',
  entropy:
    'How evenly routing spreads across all 128 experts, from 0 (one expert) to 4.85 (all 128 equally). Lower means more focused routing; higher means more spread out.',
  jev_score:
    'Neuronpedia quality score for how well a text description explains a neuron (called jev_score in Neuronpedia data), averaged across all 7.08M neurons. Higher means clearer explanations.',
  effE:
    'How many of the 128 experts effectively share the token workload. Low numbers mean a few universal hubs absorb most tokens.',
  effD:
    'Effective number of text topics an expert fires on (out of 6 topics). Near 1 means a single-topic specialist; near 6 means a generalist across all topics.',
  npmi:
    'Topic affinity score (normalized pointwise mutual information). +1 means the expert fires only on that topic, 0 means average usage, and -1 means it is never selected there.',
  coherence_z:
    'How many standard deviations an expert sits above random 1,152-neuron groups in theme similarity. Values above +2 mean its neurons share a clear theme.',
  gate_bias:
    'A fixed per-expert offset added to router scores before picking the top 8. Because all 3 passes share the same bias, positive bias favors Pass 1 hubs while negative bias holds back Pass 3 specialists.',
  attnres_block:
    'Inkling groups layers into 6-layer attention blocks: 5 local sliding-window layers followed by 1 full-attention layer. Each new block resets the running block sum.',
  mlp_message:
    'The cross-loop signal passed from the previous loop pass into the next pass. Passing it through the router weights measures how directly it drives expert switches.',
  locus_a:
    'The shared end-of-prompt token right before the model starts answering. Because every prompt ends with this exact token, routing differences cannot come from prompt wording.',
  cohens_dz:
    'Paired effect size of an expert router-score shift (harmful minus matched benign prompt). Larger magnitude means a more consistent shift across prompt pairs.',
  fdr_q:
    'False discovery rate p-value adjusted across all 6,144 expert-visits. Values below 0.05 survive multiple-testing correction.',
} as const

export type GlossaryKey = keyof typeof GLOSSARY

interface GuideBarProps {
  /** Short lead-in label shown in bold before the explanation. */
  label?: string
  /** finding: key result highlighted in soft sky. guide: reading instructions in soft slate. */
  tone?: 'finding' | 'guide'
  /** When set, swaps the body smoothly on key changes while keeping label and text inline. */
  swapKey?: string | number
  children: ReactNode
  className?: string
}

/**
 * Compact plain-English takeaway or reading guide placed directly above a chart or table.
 * Uses full hairline borders and restrained tinting to match Neuronpedia cards without clutter.
 */
export function GuideBar({ label, tone = 'finding', swapKey, children, className }: GuideBarProps) {
  const inner = (
    <p className="text-xs leading-relaxed">
      {label ? (
        <span className={cx('mr-1.5 font-semibold', tone === 'finding' ? 'text-sky-900' : 'text-slate-800')}>{label}:</span>
      ) : null}
      {children}
    </p>
  )
  return (
    <div
      className={cx(
        'rounded-lg border px-3.5 py-2',
        tone === 'finding' ? 'border-sky-200/80 bg-sky-50/50 text-slate-700' : 'border-slate-200 bg-slate-50 text-slate-600',
        className,
      )}
    >
      {swapKey === undefined ? inner : <Swap id={swapKey} as="div">{inner}</Swap>}
    </div>
  )
}

interface TermProps {
  term: GlossaryKey
  children: ReactNode
  className?: string
}

/** Inline glossary term with dotted underline and hover/click/focus tooltip definition. */
export function Term({ term, children, className }: TermProps) {
  return (
    <Tooltip content={GLOSSARY[term]} clickable>
      <span
        tabIndex={0}
        className={cx(
          'cursor-help border-b border-dotted border-slate-400 text-slate-800 transition-colors hover:border-sky-600 hover:text-sky-800 focus-visible:text-sky-800',
          className,
        )}
      >
        {children}
      </span>
    </Tooltip>
  )
}
