import type { AtlasExpert, AtlasVisit, ExpertAtlas } from '../../../data/types'
import { coreLayerVisits } from '../../../lib/visits'

/**
 * The study's rule for a pass-locked expert, behind the counts in pass_specialization: this share
 * of its activations in one pass, and at least this selection rate in that pass. A definition
 * (FINDINGS.md section 4.4), not a measurement, so it is not part of the bundles.
 */
export const PASS_LOCK_SHARE = 0.7
export const PASS_LOCK_MIN_RATE = 0.005

export type CorePass = 1 | 2 | 3

export interface HubVisit {
  visit: number
  pass: CorePass
}

/** The three visits that run physical layer 17. */
export const HUB_LAYER = 17
export const HUB_VISITS: readonly HubVisit[] = coreLayerVisits(HUB_LAYER).map((visit, index) => ({ visit, pass: (index + 1) as CorePass }))

export interface HubGroup {
  id: string
  label: string
  /** Short tag in front of the label, and its colours when it names one pass. */
  tag: string
  tagClassName?: string
  experts: readonly number[]
}

export const HUB_GROUPS: readonly HubGroup[] = [
  { id: 'early', label: 'Hubs on pass 1, pass 2 or both', tag: 'P1, P2', experts: [124, 111, 104, 3, 63] },
  { id: 'late', label: 'Active in pass 3 only', tag: 'P3', tagClassName: 'bg-amber-200 text-amber-700', experts: [87, 71, 1, 24, 125] },
]

export function atlasVisit(atlas: ExpertAtlas, visit: number): AtlasVisit | undefined {
  return atlas.visits[String(visit)]
}

export function atlasExpert(atlas: ExpertAtlas, visit: number, expert: number): AtlasExpert | undefined {
  return atlasVisit(atlas, visit)?.experts.find((entry) => entry.expert === expert)
}

export interface HubRow {
  expert: number
  /** Activation rate per entry of HUB_VISITS. */
  rates: (number | null)[]
  /** The visit where the rate is highest, and the atlas entry there. */
  peakVisit: number
  peak: AtlasExpert | undefined
}

export function hubRow(atlas: ExpertAtlas, expert: number): HubRow {
  const entries = HUB_VISITS.map((hub) => ({ visit: hub.visit, entry: atlasExpert(atlas, hub.visit, expert) }))
  const peak = entries.reduce((best, item) =>
    (item.entry?.activation_rate ?? -1) > (best.entry?.activation_rate ?? -1) ? item : best,
  )
  return {
    expert,
    rates: entries.map((item) => item.entry?.activation_rate ?? null),
    peakVisit: peak.visit,
    peak: peak.entry,
  }
}
