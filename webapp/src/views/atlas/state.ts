// URL state of the atlas: visit, expert, q and filter.

import { setParams, useEnumParam, useIntParam, useStringParam } from '../../app/router'
import { N_VISITS } from '../../lib/visits'
import { FILTERS, type ExpertFilter } from './model'

const DEFAULT_VISIT = 35
const DEFAULT_EXPERT = 53
const LAST_EXPERT = 127

export interface AtlasState {
  visit: number
  expert: number
  query: string
  filter: ExpertFilter
  setVisit: (visit: number) => void
  setExpert: (expert: number) => void
  setQuery: (query: string) => void
  setFilter: (filter: ExpertFilter) => void
  /** Sets visit and expert in one step. */
  select: (visit: number, expert: number) => void
}

function select(visit: number, expert: number): void {
  setParams({
    visit: visit === DEFAULT_VISIT ? null : visit,
    expert: expert === DEFAULT_EXPERT ? null : expert,
  })
}

/** Visits without explanations fall back to the default visit. */
export function useAtlasState(anchors: ReadonlySet<number>): AtlasState {
  const [requested, setVisit] = useIntParam('visit', DEFAULT_VISIT, 0, N_VISITS - 1)
  const [expert, setExpert] = useIntParam('expert', DEFAULT_EXPERT, 0, LAST_EXPERT)
  const [query, setQuery] = useStringParam('q', '')
  const [filter, setFilter] = useEnumParam('filter', FILTERS, 'all')
  const visit = anchors.has(requested) ? requested : DEFAULT_VISIT
  return { visit, expert, query, filter, setVisit, setExpert, setQuery, setFilter, select }
}
