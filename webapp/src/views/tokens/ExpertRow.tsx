import { hrefFor } from '../../app/router'
import { Meter } from '../../charts'
import type { AtlasExpert } from '../../data/types'
import { visitColor } from '../../lib/colors'
import type { RankedExpert } from '../../lib/experts'
import { expertTag, fmt, visitTag } from '../../lib/format'
import { cssVars } from '../../lib/motion'
import { visitInfo } from '../../lib/visits'
import { cx, ExpertTag, ExternalLink } from '../../ui'
import type { PassMark } from './columns'
import { Swapped } from './motion'

/** Fixed, because the curves between the columns are computed from it. Matches h-9. */
export const ROW_HEIGHT = 36
/** Routing weights are stored with one decimal. */
export const WEIGHT_DIGITS = 1
/** Some stored descriptions run to thousands of characters. One line never shows more than this. */
const MAX_DESCRIPTION = 240

type Explanations = ReadonlyMap<number, AtlasExpert> | null

/** Expert tag, linked to the atlas when the visit is part of it. */
export function AtlasTag({ expert, visit, linked }: { expert: number; visit: number; linked: boolean }) {
  if (!linked) return <ExpertTag expert={expert} className="text-xs font-medium text-slate-800" />
  return (
    <a
      href={hrefFor('atlas', { visit, expert })}
      aria-label={`${expertTag(expert)} at ${visitTag(visit)} in the expert atlas`}
      className="tx text-xs font-medium text-sky-700 underline-offset-2 hover:text-sky-800 hover:underline"
    >
      <ExpertTag expert={expert} />
    </a>
  )
}

function Explanation({ entry }: { entry: AtlasExpert | undefined }) {
  const neuron: AtlasExpert['top_pos'][number] | undefined = entry?.top_pos[0]
  if (!neuron) return <div className="text-mini leading-3.5! text-slate-500">no scored neurons</div>
  const text = neuron.description.slice(0, MAX_DESCRIPTION)
  return (
    <div className="flex min-w-0 text-mini leading-3.5!">
      <ExternalLink href={neuron.url} title={`Top positive neuron U${neuron.unit}: ${text}`} className="max-w-full min-w-0 gap-1!">
        <span className="num shrink-0 text-slate-500">U{neuron.unit}</span>
        <span className="min-w-0 truncate">{text}</span>
      </ExternalLink>
    </div>
  )
}

/** Wash of the tag on an expert that enters at this pass. */
const NEW_TAG: Record<0 | 1 | 2 | 3, string> = {
  0: 'bg-slate-100 text-slate-600',
  1: 'bg-sky-100 text-sky-700',
  2: 'bg-indigo-100 text-indigo-700',
  3: 'bg-amber-100 text-amber-700',
}

function MarkTag({ mark, passNum }: { mark: PassMark; passNum: 0 | 1 | 2 | 3 }) {
  const shape = 'rounded px-1.5 py-px text-micro font-semibold whitespace-nowrap'
  if (mark.kind === 'new') return <span className={cx(shape, NEW_TAG[passNum])}>New this pass</span>
  if (mark.kind === 'kept') return <span className={cx(shape, 'bg-slate-100 text-slate-600')}>Kept from prev pass</span>
  const later = mark.passes.map((pass) => `P${pass}`).join(', ')
  return <span className="text-micro whitespace-nowrap text-slate-500">{later === '' ? `Pass ${passNum} only` : `Also on ${later}`}</span>
}

interface ExpertRowProps {
  item: RankedExpert
  visit: number
  /** Token and layer on show. Content is swapped in place when it changes. */
  swapId: string
  /** Shared upper end of the bars. null when the trace has no weights. */
  maxWeight: number | null
  mark: PassMark
  explanations: Explanations
  highlighted: boolean
  onHighlight: (expert: number | null) => void
  /** Delay of the bar on first view, in ms. */
  growDelay: number
}

/** One rank of a pass column. The row stays mounted across selections, so its bar moves to the new weight. */
export function ExpertRow({ item, visit, swapId, maxWeight, mark, explanations, highlighted, onHighlight, growDelay }: ExpertRowProps) {
  const { expert, weight } = item
  const weighted = weight !== null && maxWeight !== null
  const tag = (
    <Swapped id={swapId} className="inline-flex">
      <MarkTag mark={mark} passNum={visitInfo(visit).passNum} />
    </Swapped>
  )
  return (
    <li
      data-testid="expert-row"
      data-expert={expert}
      // The row has no action of its own, so it is no tab stop. Focus on a link inside it still marks the row.
      onMouseEnter={() => onHighlight(expert)}
      onMouseLeave={() => onHighlight(null)}
      onFocus={() => onHighlight(expert)}
      onBlur={() => onHighlight(null)}
      style={cssVars({ '--grow-delay': `${growDelay}ms` })}
      className={cx('flex h-9 items-center gap-2 border-b border-slate-100 px-3 transition-colors duration-150 last:border-b-0', highlighted && 'bg-sky-50')}
    >
      <Swapped id={swapId} className="inline-block w-9 shrink-0">
        <AtlasTag expert={expert} visit={visit} linked={explanations !== null} />
      </Swapped>
      <div className="min-w-0 flex-1">
        {weighted ? (
          <div className="flex h-4 items-center gap-2">
            <Meter value={weight} max={maxWeight} color={visitColor(visit)} className="min-w-0 flex-1" ariaLabel={`Routing weight ${fmt(weight, WEIGHT_DIGITS)}`} />
            <Swapped id={swapId} className="num inline-block w-7 shrink-0 text-right text-mini font-medium text-slate-700">
              {fmt(weight, WEIGHT_DIGITS)}
            </Swapped>
            {/* The slot has one width on every pass, so that bars have the same length scale in every column. */}
            <span className="flex w-30 shrink-0 justify-end">{tag}</span>
          </div>
        ) : (
          <div className="flex h-4 items-center">{tag}</div>
        )}
        {explanations ? (
          <Swapped id={swapId} as="div" className="min-w-0">
            <Explanation entry={explanations.get(expert)} />
          </Swapped>
        ) : null}
      </div>
    </li>
  )
}
