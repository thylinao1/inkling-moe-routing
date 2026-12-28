import type { ExpertAtlas } from '../../data/types'
import { PASS, PASS_TEXT } from '../../lib/colors'
import { fmt, fmtPct, visitTag } from '../../lib/format'
import { coreLayerVisits, visitInfo } from '../../lib/visits'
import { cx, StatCell, StatStrip, Swap } from '../../ui'
import type { ExpertRow } from './model'
import { Muted, SlotNote, SlotPane } from './parts'
import { PassSplit } from './PassSplit'

interface PassRatesProps {
  atlas: ExpertAtlas
  expert: number
  visit: number
  selection: string
}

/** Share of tokens that select the expert on each of the three visits of its layer. */
function PassRates({ atlas, expert, visit, selection }: PassRatesProps) {
  const visits = coreLayerVisits(visitInfo(visit).physicalLayer)
  return (
    <div className="mt-3">
      <p className="mb-1 text-mini text-slate-500">Share of tokens that select it, pass by pass</p>
      <StatStrip className="grid-cols-3">
        {visits.map((passVisit) => {
          const { passNum } = visitInfo(passVisit)
          const record = atlas.visits[String(passVisit)]?.experts.find((entry) => entry.expert === expert)
          const current = passVisit === visit
          return (
            <StatCell key={passVisit} className={cx('relative px-2! py-1.5!', current && 'bg-slate-50!')}>
              <div className="num text-micro" style={{ color: PASS_TEXT[passNum] }}>
                P{passNum} · {visitTag(passVisit)}
              </div>
              <Swap id={selection} className={cx('num text-xs text-slate-900', current && 'font-bold')}>
                {fmtPct(record?.activation_rate, 2)}
              </Swap>
              {current ? <span aria-hidden className="absolute inset-x-0 bottom-0 h-0.5" style={{ background: PASS[passNum] }} /> : null}
            </StatCell>
          )
        })}
      </StatStrip>
    </div>
  )
}

interface PassPaneProps {
  atlas: ExpertAtlas
  row: ExpertRow
  visit: number
  selection: string
  order: number
}

export function PassPane({ atlas, row, visit, selection, order }: PassPaneProps) {
  const { pass_share: shares, pass_js_spec: specialisation } = row.data
  return (
    <SlotPane label="Pass share" help="Split of this expert's activations over the three passes of its physical layer." order={order}>
      {shares ? (
        <>
          <p className="mb-1.5 text-right text-mini text-slate-500">
            Pass concentration{' '}
            <Swap id={selection} className="num font-semibold text-slate-900">
              {fmt(specialisation, 4)}
            </Swap>
          </p>
          <PassSplit shares={shares} selection={selection} />
          <PassRates atlas={atlas} expert={row.id} visit={visit} selection={selection} />
          <SlotNote>
            Measures how concentrated activations are in one pass (0 = even across all 3 passes, higher = locked to one pass).
          </SlotNote>
        </>
      ) : (
        <Muted>This layer runs once, outside the loop.</Muted>
      )}
    </SlotPane>
  )
}
