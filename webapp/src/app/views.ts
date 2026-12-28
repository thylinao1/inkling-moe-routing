import { lazy, type ComponentType, type LazyExoticComponent } from 'react'
import type { BundleKey } from '../data/types'
import type { ViewId } from '../lib/route'

type ViewModule = Promise<{ default: ComponentType }>

export interface ViewEntry {
  id: ViewId
  /** Full name, used as the page title and in the context band. */
  label: string
  /** Name in the top bar. It is the start of the full name. */
  short: string
  /** Bundles the view reads, preloaded when its tab is hovered or focused. */
  bundles: readonly BundleKey[]
  /** Fetches the code of the view. Repeated calls share one request. */
  load: () => ViewModule
  component: LazyExoticComponent<ComponentType>
}

function view(id: ViewId, label: string, short: string, bundles: readonly BundleKey[], load: () => ViewModule): ViewEntry {
  return { id, label, short, bundles, load, component: lazy(load) }
}

export const VIEWS: readonly ViewEntry[] = [
  view('overview', 'Overview & Block Sawtooth', 'Overview', ['overview', 'atlas', 'refusal'], () => import('../views/overview')),
  view('tokens', 'Token Routing & Skip-Loop Compare', 'Token Routing', ['traces', 'atlas'], () => import('../views/tokens')),
  view('atlas', 'Expert Atlas & Neuronpedia MoE Slot', 'Expert Atlas', ['atlas', 'overview'], () => import('../views/atlas')),
  view('refusal', 'Refusal Diffs & Causal Masking', 'Refusal Diffs', ['refusal', 'atlas'], () => import('../views/refusal')),
]

export const ParityPanel = lazy(() => import('../views/parity'))

/** Value of the `panel` URL param that opens the parity and caveats drawer. */
export const PARITY_PANEL = 'parity'
