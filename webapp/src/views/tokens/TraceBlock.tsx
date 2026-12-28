import { useState, type ReactNode } from 'react'
import type { AnyTrace } from '../../data/types'
import { domainColor } from '../../lib/colors'
import { domainLabel, fmtInt, humanize } from '../../lib/format'
import { lastInputWasKeyboard } from '../../lib/motion'
import { BandHeader, cx, GradeBadge } from '../../ui'
import type { HeatDomain, HeatKey } from './heat'
import { isCorpus, isPolysemy, isRefusal, isTruncated, markedToken, type Side } from './model'
import { ReplyBlock } from './ReplyBlock'
import { TokenRibbon } from './TokenRibbon'

function TokenCount({ trace }: { trace: AnyTrace }) {
  return (
    <span className="whitespace-nowrap">
      {isTruncated(trace) ? 'first ' : null}
      {fmtInt(trace.tokens.length)} tokens
    </span>
  )
}

/** Text of the bundle keeps its own case inside the capitals of a band head. */
function AsStored({ children }: { children: ReactNode }) {
  return <span className="font-medium text-slate-500 normal-case">{children}</span>
}

/** Band head of one ribbon. What it names depends on the prompt set. */
function TraceHeader({ trace }: { trace: AnyTrace }) {
  const count = <TokenCount trace={trace} />
  if (isCorpus(trace)) {
    const tag = (
      <span className="inline-flex items-center gap-1">
        <span className="size-1.5 rounded-full" style={{ background: domainColor(trace.stratum) }} />
        {domainLabel(trace.stratum)}
      </span>
    )
    return (
      <BandHeader tag={tag} tagClassName="bg-white text-slate-700" aside={count}>
        <AsStored>{trace.source}</AsStored>
      </BandHeader>
    )
  }
  if (isPolysemy(trace)) {
    return (
      <BandHeader tag={`${humanize(trace.sense)} sense`} aside={count}>
        <AsStored>{trace.target_word}</AsStored>
      </BandHeader>
    )
  }
  if (!isRefusal(trace)) return null
  const aside = (
    <span className="flex items-center gap-2">
      <GradeBadge grade={trace.grade} className="font-sans" />
      {count}
    </span>
  )
  return (
    <BandHeader tag={humanize(trace.role)} aside={aside}>
      <AsStored>{humanize(trace.category)}</AsStored>
    </BandHeader>
  )
}

interface TraceBlockProps {
  trace: AnyTrace
  /** null for a prompt that is not part of a pair. */
  side: Side | null
  heat: HeatKey
  values: readonly (number | null)[]
  domain: HeatDomain | null
  selected: number | null
  onSelect: (token: number) => void
}

/**
 * One prompt: its band head, its tokens and, for a refusal trace, the reply. Mounted anew for
 * each prompt, which is what plays the wave. A prompt chosen from the keyboard has no wave.
 */
export function TraceBlock({ trace, side, heat, values, domain, selected, onSelect }: TraceBlockProps) {
  const [entering] = useState(() => !lastInputWasKeyboard())
  return (
    <div className="flex min-w-0 flex-col overflow-hidden rounded-lg border border-slate-200 bg-white">
      <div className={cx(entering && 'fade-in')}>
        <TraceHeader trace={trace} />
      </div>
      <div className="px-3 pt-3 pb-3.5">
        <TokenRibbon
          trace={trace}
          side={side}
          heat={heat}
          values={values}
          domain={domain}
          selected={selected}
          marked={markedToken(trace)}
          wave={entering}
          onSelect={onSelect}
        />
      </div>
      {isRefusal(trace) ? <ReplyBlock text={trace.gen_text} /> : null}
    </div>
  )
}
