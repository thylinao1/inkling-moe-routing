import { useBundles } from '../data/bundles'
import { fmtCompact, fmtInt } from '../lib/format'
import { Swap, useSections } from '../ui'
import { hrefFor } from './router'
import type { ViewEntry } from './views'

const NEEDS = ['overview'] as const

function Fact({ value, label }: { value: string; label: string }) {
  return (
    <li className="flex items-baseline gap-1 whitespace-nowrap">
      <span className="num font-semibold text-sky-800">{value}</span>
      <span className="text-slate-600">{label}</span>
    </li>
  )
}

/** Architecture facts, read from the overview bundle. */
function ModelFacts() {
  const bundles = useBundles(NEEDS)
  if (bundles.status !== 'ready') return null
  const arch = bundles.data.overview.architecture
  const neurons = arch.num_visits * arch.n_experts * arch.intermediate_size
  return (
    <ul aria-label="Model architecture" className="fade-in hidden shrink-0 items-center gap-4 md:flex">
      <Fact value={fmtInt(arch.num_visits)} label="Visits" />
      <Fact value={fmtInt(arch.n_experts)} label="Experts" />
      <Fact value={`top-${arch.top_k}`} label="routing" />
      <Fact value={fmtInt(arch.n_shared_experts)} label="Shared Experts" />
      <Fact value={fmtCompact(neurons)} label="Neurons" />
    </ul>
  )
}

function Divider() {
  return (
    <span aria-hidden className="text-slate-400">
      /
    </span>
  )
}

/**
 * The slate band under the top bar, as on neuronpedia.org: where the reader is (model, view and
 * the section in view) at the left, the facts of the model at the right, and the reading
 * position as a hairline along the bottom edge.
 */
export function ContextBand({ view }: { view: ViewEntry }) {
  const { entries, activeId } = useSections()
  const section = entries.find((entry) => entry.id === activeId)
  return (
    <div className="relative flex h-9 items-center justify-between gap-6 bg-slate-200 px-5 text-xs text-slate-600">
      <nav aria-label="Location" className="min-w-0">
        <ol className="flex min-w-0 items-center gap-2 whitespace-nowrap">
          <li>
            <a href={hrefFor('overview')} className="tx hover:text-sky-700">
              Inkling 2 Mini
            </a>
          </li>
          <Divider />
          <li aria-current="page" className="font-medium text-slate-800">
            {view.label}
          </li>
          {section ? (
            <>
              <Divider />
              <li className="min-w-0 truncate">
                <Swap id={section.id}>{section.label}</Swap>
              </li>
            </>
          ) : null}
        </ol>
      </nav>
      <ModelFacts />
      <span aria-hidden className="scroll-progress absolute inset-x-0 bottom-0 h-0.5 bg-sky-600" />
    </div>
  )
}
