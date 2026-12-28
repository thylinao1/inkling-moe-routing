import type { ReactNode } from 'react'
import { fmtInt } from '../../lib/format'
import { Badge, Stepper } from '../../ui'
import { heatFill } from './heat'
import { isCorpus, printableToken, specialTokenName, tokenClassLabel, traceLabel, visibleToken } from './model'
import { Swapped } from './motion'
import { selectToken, type TokenState } from './useTokenState'

/** Tokens shown on either side of the selected one. */
const CONTEXT = 5

function contextText(tokens: readonly string[]): string {
  return tokens.map(printableToken).join('')
}

/** Head of the inspector: steps through the prompt and shows the selected token in its context. */
export function SelectedToken({ state }: { state: TokenState }) {
  const { trace, side, token, group, heat, heatLists, domain } = state
  const text = trace.tokens[token]
  const last = trace.tokens.length - 1
  const step = (to: number): (() => void) | undefined => (to < 0 || to > last ? undefined : () => selectToken(side, to))
  const swapId = `${trace.id}:${token}`
  const position: ReactNode = (
    <span className="inline-block min-w-[12ch] text-center">
      {fmtInt(token)} <span className="font-normal text-slate-500">(0 to {fmtInt(last)})</span>
    </span>
  )
  return (
    <div className="flex flex-wrap items-center gap-x-4 gap-y-2.5">
      <Stepper
        label="Token"
        value={position}
        onPrev={step(token - 1)}
        onNext={step(token + 1)}
        prevLabel={token > 0 ? `Token ${token - 1}` : undefined}
        nextLabel={token < last ? `Token ${token + 1}` : undefined}
        testId="token-stepper"
      />
      <Swapped id={swapId} as="div" className="num flex max-w-full min-w-0 items-center text-xs whitespace-pre text-slate-500">
        {/* Model text, shown as stored. The part before the token is cut at its far end. */}
        <span data-raw className="flex min-w-0 justify-end overflow-hidden">
          <span className="shrink-0">{contextText(trace.tokens.slice(Math.max(0, token - CONTEXT), token))}</span>
        </span>
        <span
          data-raw
          className="mx-1 shrink-0 rounded-md border border-slate-300 bg-slate-50 px-2.5 py-1 text-base font-medium text-slate-900"
          style={{ backgroundColor: heatFill(heat, heatLists[side][token], domain) }}
        >
          {specialTokenName(text) === null ? visibleToken(text).trimStart() : text}
        </span>
        <span data-raw className="min-w-0 overflow-hidden">
          {contextText(trace.tokens.slice(token + 1, token + 1 + CONTEXT))}
        </span>
      </Swapped>
      <span className="flex items-center gap-3">
        {isCorpus(trace) ? (
          <Swapped id={trace.token_classes[token]} className="inline-flex">
            <Badge>{tokenClassLabel(trace.token_classes[token])}</Badge>
          </Swapped>
        ) : null}
        <span className="text-xs text-slate-600">{traceLabel(group, trace)}</span>
      </span>
    </div>
  )
}
