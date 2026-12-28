import { hrefFor } from '../../../app/router'
import { Meter } from '../../../charts'
import type { GateBiasSpotlight } from '../../../data/types'
import { PASS, PASS_TEXT } from '../../../lib/colors'
import { fmt, fmtPct, visitTag } from '../../../lib/format'
import { cssVars } from '../../../lib/motion'
import { BandHeader, cx, ExpertTag, ExternalLink, Th, Tooltip } from '../../../ui'
import { HUB_LAYER, HUB_VISITS, type CorePass, type HubRow } from './hubData'

export interface HubRowGroup {
  id: string
  label: string
  tag: string
  tagClassName?: string
  rows: readonly HubRow[]
}

const COLUMN_COUNT = 6
/** The last row that still waits for its own turn, and the wait between the bars of two rows. */
const MAX_STAGGER = 10
const METER_STEP_MS = 40
const METER_LEAD_MS = 120
const GATE_BIAS_NOTE = 'Router bias is stored for the spotlight experts only.'

function formatRate(rate: number | null): string {
  return rate === 0 ? '0%' : fmtPct(rate, 1)
}

function RateCell({ rate, pass, isPeak }: { rate: number | null; pass: CorePass; isPeak: boolean }) {
  return (
    <td className="px-2 py-2">
      <div className="flex items-center gap-2">
        <Meter value={rate ?? 0} color={PASS[pass]} height={6} />
        <span className={cx('num w-12 shrink-0 text-right text-xs', isPeak ? 'font-semibold text-slate-900' : 'text-slate-600')}>
          {formatRate(rate)}
        </span>
      </div>
    </td>
  )
}

function GateBiasCell({ spotlight }: { spotlight: GateBiasSpotlight | undefined }) {
  return (
    <td className="px-2 py-2 text-right text-xs">
      {spotlight ? (
        <span className="num text-slate-800">{fmt(spotlight.gate_bias, 4)}</span>
      ) : (
        <Tooltip content={GATE_BIAS_NOTE}>
          <span tabIndex={0} className="num text-slate-500 underline decoration-slate-300 decoration-dotted underline-offset-2">
            {fmt(null)}
          </span>
        </Tooltip>
      )}
    </td>
  )
}

function ExplanationCell({ row }: { row: HubRow }) {
  const neuron = row.peak?.top_pos[0]
  return (
    <td className="py-2 pr-3 pl-4 text-xs">
      <div className="flex items-baseline gap-2">
        <span className="num shrink-0 text-mini text-slate-500">{visitTag(row.peakVisit)}</span>
        {neuron ? (
          <ExternalLink href={neuron.url} className="min-w-0 max-w-full">
            <bdi title={neuron.description} className="block max-w-[34ch] min-w-0 truncate">
              {neuron.description}
            </bdi>
          </ExternalLink>
        ) : (
          <span className="text-slate-500">no scored neurons</span>
        )}
      </div>
    </td>
  )
}

function ExpertRow({ row, spotlights, order }: { row: HubRow; spotlights: readonly GateBiasSpotlight[]; order: number }) {
  const turn = Math.min(order, MAX_STAGGER)
  return (
    <tr
      className="rise-in border-t border-slate-100 transition-colors duration-150 hover:bg-slate-50"
      style={cssVars({ '--i': turn, '--grow-delay': `${METER_LEAD_MS + turn * METER_STEP_MS}ms` })}
    >
      <th scope="row" className="py-2 pr-2 pl-3 text-left font-normal">
        <a
          href={hrefFor('atlas', { visit: row.peakVisit, expert: row.expert })}
          aria-label={`E${row.expert} at ${visitTag(row.peakVisit)} in the expert atlas`}
          className="group inline-flex rounded"
        >
          <ExpertTag
            expert={row.expert}
            variant="boxed"
            className="transition-colors duration-150 group-hover:border-sky-200 group-hover:bg-sky-50 group-hover:text-sky-700"
          />
        </a>
      </th>
      {HUB_VISITS.map((hub, index) => (
        <RateCell key={hub.visit} rate={row.rates[index] ?? null} pass={hub.pass} isPeak={hub.visit === row.peakVisit} />
      ))}
      <GateBiasCell spotlight={spotlights.find((entry) => entry.physical_layer === HUB_LAYER && entry.expert === row.expert)} />
      <ExplanationCell row={row} />
    </tr>
  )
}

interface HubMatrixProps {
  groups: readonly HubRowGroup[]
  spotlights: readonly GateBiasSpotlight[]
}

/** Rows in the groups above, so the rows arrive in one order across the groups. */
function rowsBefore(groups: readonly HubRowGroup[], groupIndex: number): number {
  return groups.slice(0, groupIndex).reduce((total, group) => total + group.rows.length, 0)
}

/** Activation rate of the listed L17 experts on each pass, with gate.bias and one explanation. */
export function HubMatrix({ groups, spotlights }: HubMatrixProps) {
  return (
    <div className="scroll-quiet relative overflow-x-auto overflow-y-hidden rounded-lg border border-slate-200">
      <table className="w-full min-w-[720px] table-fixed border-collapse">
        <caption className="sr-only">Activation rate of the listed experts at L{HUB_LAYER} on passes 1, 2 and 3</caption>
        <colgroup>
          <col className="w-[72px]" />
          <col className="w-[16%]" />
          <col className="w-[16%]" />
          <col className="w-[16%]" />
          <col className="w-20" />
          <col />
        </colgroup>
        <thead>
          <tr>
            <Th className="pl-3">Expert</Th>
            {HUB_VISITS.map((hub) => (
              <Th key={hub.visit}>
                <span style={{ color: PASS_TEXT[hub.pass] }}>
                  Pass {hub.pass} · <span className="num">{visitTag(hub.visit)}</span>
                </span>
              </Th>
            ))}
            <Th align="right">Router bias</Th>
            <Th className="pl-4">Top neuron explanation at peak pass</Th>
          </tr>
        </thead>
        {groups.map((group, groupIndex) => (
          <tbody key={group.id}>
            <tr className="border-t border-slate-200">
              <th scope="rowgroup" colSpan={COLUMN_COUNT} className="p-0 text-left font-normal">
                <BandHeader tag={group.tag} tagClassName={group.tagClassName} aside={`${group.rows.length} experts`}>
                  {group.label}
                </BandHeader>
              </th>
            </tr>
            {group.rows.map((row, index) => (
              <ExpertRow key={row.expert} row={row} spotlights={spotlights} order={rowsBefore(groups, groupIndex) + index} />
            ))}
          </tbody>
        ))}
      </table>
    </div>
  )
}
