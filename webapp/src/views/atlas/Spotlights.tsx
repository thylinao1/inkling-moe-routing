import { cx } from '../../ui'

interface Spotlight {
  label: string
  visit: number
  expert: number
}

const SPOTLIGHTS: readonly Spotlight[] = [
  { label: 'L11 E53 Refusal', visit: 35, expert: 53 },
  { label: 'L17 E124 Pass 1 & 2 Hub', visit: 17, expert: 124 },
  { label: 'L17 E3 Pass 2 Hub', visit: 29, expert: 3 },
  { label: 'L17 E24 Pass 3 Only', visit: 41, expert: 24 },
  { label: 'V24 E22 Code', visit: 24, expert: 22 },
  { label: 'V42 E103 SQL Primary Key', visit: 42, expert: 103 },
]

interface SpotlightsProps {
  visit: number
  expert: number
  onSelect: (visit: number, expert: number) => void
}

/** Shortcuts to named experts. Each sets the visit and the expert together. */
export function Spotlights({ visit, expert, onSelect }: SpotlightsProps) {
  return (
    <div data-testid="spotlights" role="group" aria-label="Spotlights" className="flex items-baseline gap-3">
      <span className="shrink-0 text-mini font-medium text-slate-500">Spotlights</span>
      <div className="flex min-w-0 flex-wrap gap-1">
        {SPOTLIGHTS.map((spotlight) => {
          const active = spotlight.visit === visit && spotlight.expert === expert
          return (
            <button
              key={spotlight.label}
              type="button"
              data-testid="spotlight"
              aria-pressed={active}
              onClick={() => onSelect(spotlight.visit, spotlight.expert)}
              className={cx(
                'tx press rounded border px-1.5 py-px text-mini whitespace-nowrap',
                active
                  ? 'border-sky-200 bg-sky-50 font-medium text-sky-700'
                  : 'border-transparent bg-slate-100 text-slate-600 hover:bg-sky-100 hover:text-sky-700',
              )}
            >
              {spotlight.label}
            </button>
          )
        })}
      </div>
    </div>
  )
}
