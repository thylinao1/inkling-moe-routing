import { Fragment, type KeyboardEvent } from 'react'
import type { AnyTrace } from '../../data/types'
import { fmt } from '../../lib/format'
import { cssVars, lastInputWasKeyboard } from '../../lib/motion'
import { cx } from '../../ui'
import { HEAT_LABEL, heatFill, type HeatDomain, type HeatKey } from './heat'
import { printableToken, specialTokenName, visibleToken, type Side } from './model'

/** Chat special tokens read as markup: smaller, with quiet delimiters. */
export function TokenText({ token }: { token: string }) {
  const special = specialTokenName(token)
  if (special === null) return <>{printableToken(token)}</>
  return (
    <span className="text-micro">
      <span className="text-slate-500">{'<|'}</span>
      <span className="text-slate-700">{special}</span>
      <span className="text-slate-500">{'|>'}</span>
    </span>
  )
}

const STEP: Record<string, number> = { ArrowRight: 1, ArrowDown: 1, ArrowLeft: -1, ArrowUp: -1 }

/** Arrow keys, Home and End move focus along the ribbon; Enter or Space selects. */
function moveFocus(event: KeyboardEvent<HTMLDivElement>): void {
  const step = STEP[event.key]
  if (step === undefined && event.key !== 'Home' && event.key !== 'End') return
  const chips = Array.from(event.currentTarget.querySelectorAll<HTMLButtonElement>('button[data-index]'))
  if (chips.length === 0) return
  const current = chips.findIndex((chip) => chip === document.activeElement)
  const last = chips.length - 1
  const next = step === undefined ? (event.key === 'Home' ? 0 : last) : Math.min(last, Math.max(0, current + step))
  event.preventDefault()
  chips[next].focus()
}

/** Last step of the wave: later tokens arrive together, so a long prompt takes no longer. */
const WAVE_CAP = 48

interface TokenRibbonProps {
  trace: AnyTrace
  /** null for a prompt that is not part of a pair. */
  side: Side | null
  heat: HeatKey
  values: readonly (number | null)[]
  domain: HeatDomain | null
  /** null when the selected token is in the other trace of the pair. */
  selected: number | null
  marked: number | null
  /** The tokens arrive one after the other when the ribbon mounts. */
  wave: boolean
  onSelect: (token: number) => void
}

export function TokenRibbon({ trace, side, heat, values, domain, selected, marked, wave, onSelect }: TokenRibbonProps) {
  const tabStop = selected ?? marked ?? 0
  return (
    <div role="group" aria-label="Tokens of the prompt" data-instant={lastInputWasKeyboard()} onKeyDown={moveFocus} className="flex flex-wrap items-center gap-y-1">
      {trace.tokens.map((token, index) => (
        <Fragment key={index}>
          <button
            type="button"
            data-testid="token-chip"
            data-index={index}
            data-side={side ?? undefined}
            aria-pressed={index === selected}
            aria-label={`Token ${index}: ${visibleToken(token)}${index === marked ? ', underlined' : ''}`}
            title={`Token ${index} · ${HEAT_LABEL[heat]} ${fmt(values[index])}`}
            tabIndex={index === tabStop ? 0 : -1}
            onClick={() => onSelect(index)}
            style={{ ...cssVars({ '--i': Math.min(index, WAVE_CAP) }), backgroundColor: heatFill(heat, values[index], domain) }}
            className={cx(
              'tok-chip press num relative inline-flex h-6 items-center rounded-[3px] px-px text-xs whitespace-pre text-slate-800',
              wave && 'tok-wave',
              index === selected ? 'z-10 ring-2 ring-slate-900' : 'hover:z-10 hover:ring-1 hover:ring-slate-400',
            )}
          >
            <TokenText token={token} />
            {index === marked ? <span aria-hidden className="absolute inset-x-0.5 bottom-0 h-0.5 rounded-full bg-sky-600" /> : null}
          </button>
          {token.includes('\n') ? <span aria-hidden className="h-0 basis-full" /> : null}
        </Fragment>
      ))}
    </div>
  )
}
