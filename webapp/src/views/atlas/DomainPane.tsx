import { expertTag, fmt } from '../../lib/format'
import type { ExpertRow } from './model'
import { NpmiBars } from './NpmiBars'
import { Muted, SlotNote, SlotPane } from './parts'

/** NPMI of a domain in which the expert is never selected. */
const NPMI_FLOOR = -1
/** Smallest half-width of the NPMI axis, so that values near zero draw as near-zero bars. */
const NPMI_MIN_BOUND = 0.1

interface DomainPaneProps {
  row: ExpertRow
  domains: readonly string[]
  selection: string
  order: number
}

export function DomainPane({ row, domains, selection, order }: DomainPaneProps) {
  const values = row.data.domain_npmi
  const items = domains.flatMap((domain, index) => {
    const value = values[index]
    return value === undefined ? [] : [{ domain, value, emphasis: domain === row.domain }]
  })
  return (
    <SlotPane label="Topic affinity" help="How strongly this expert favors each text topic, measured with normalized pointwise mutual information." order={order}>
      {row.domain === null ? (
        <Muted>No prompt tokens select this expert on this visit.</Muted>
      ) : (
        <>
          <NpmiBars
            ariaLabel={`Topic affinity of ${expertTag(row.id)} across the six text topics`}
            items={items}
            bound={Math.max(NPMI_MIN_BOUND, ...items.map((item) => Math.abs(item.value)))}
            selection={selection}
          />
          <SlotNote>
            +1 = only fires on this topic, 0 = average usage, <span className="num">{fmt(NPMI_FLOOR, 2)}</span> = never selected on this topic.
          </SlotNote>
        </>
      )}
    </SlotPane>
  )
}
