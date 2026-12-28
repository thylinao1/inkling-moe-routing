import { useMemo } from 'react'
import type { ParityVisit } from '../../data/types'
import { Band } from './PanelCard'
import { VisitProfile } from './VisitProfile'
import { seriesByVisit } from './visitSeries'

const DIGITS = 4

/** Top-8 overlap between the two runs at each visit. */
export function OverlapStrip({ perVisit }: { perVisit: readonly Partial<ParityVisit>[] }) {
  const values = useMemo(() => seriesByVisit(perVisit.map((row) => [row.visit, row.top8_overlap_mean] as const)), [perVisit])
  return (
    <VisitProfile
      values={values}
      digits={DIGITS}
      subject="Mean top-8 overlap"
      quantity="top-8 overlap"
      darker="low"
      legend="Darker cells have lower overlap."
    >
      {(readout, plot) => (
        <Band title="Top-8 overlap by visit" aside={readout}>
          {plot}
        </Band>
      )}
    </VisitProfile>
  )
}
