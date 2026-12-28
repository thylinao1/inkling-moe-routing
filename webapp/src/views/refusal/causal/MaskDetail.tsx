import { useMemo } from 'react'
import { ScaleLegend, VisitRail } from '../../../charts'
import type { CausalCondition, ConditionKey } from '../../../data/types'
import { INK, PASS_TEXT, tint } from '../../../lib/colors'
import { expertTag, fmtInt, visitTag } from '../../../lib/format'
import { coordLabel, STAGES } from '../../../lib/visits'
import { Panel, Swap } from '../../../ui'
import { CONDITIONS } from '../constants'
import { maskedVisits, type MaskedVisit } from './masks'

interface MaskDetailProps {
  conditions: Record<ConditionKey, CausalCondition>
  selected: ConditionKey
}

/** Where in the 48 visits the mask of the selected condition sits. */
export function MaskDetail({ conditions, selected }: MaskDetailProps) {
  const spec = CONDITIONS.find((condition) => condition.key === selected) ?? CONDITIONS[0]
  const masked = useMemo(() => maskedVisits(conditions[spec.key]), [conditions, spec.key])
  // The largest count over all conditions, so one shade means the same number in each of them.
  const maxPerVisit = useMemo(
    () => Math.max(1, ...Object.values(conditions).flatMap((condition) => maskedVisits(condition).map((entry) => entry.experts.length))),
    [conditions],
  )
  const countAt = new Map(masked.map((entry) => [entry.visit, entry.experts.length]))
  return (
    <Panel label="Mask of the selected condition" tone="raised">
      <div className="mb-2 flex flex-wrap items-baseline gap-x-3 gap-y-0.5">
        <h3 className="text-xs font-semibold text-slate-900">
          <Swap id={spec.key}>{spec.name}</Swap>
        </h3>
        <p key={spec.key} className="fade-in min-w-0 flex-1 basis-64 text-mini text-slate-500">
          {spec.description}
        </p>
        <ScaleLegend label="Masked experts per visit" lo="0" hi={fmtInt(maxPerVisit)} gradient={`linear-gradient(to right, #ffffff, ${INK[700]})`} width={64} />
      </div>
      <VisitRail
        size="md"
        showStages
        ariaLabel={`Masked visits: ${spec.name}`}
        fill={(visit) => {
          const count = countAt.get(visit)
          return count === undefined ? null : tint(INK[700], count / maxPerVisit)
        }}
        describe={(visit) => `${coordLabel(visit)}, masked experts: ${countAt.get(visit) ?? 0}`}
      />
      <MaskList key={spec.key} masked={masked} />
    </Panel>
  )
}

/** The masked experts written out, stage by stage. */
function MaskList({ masked }: { masked: readonly MaskedVisit[] }) {
  return (
    <div className="fade-in mt-2.5 flex min-h-8 flex-wrap content-start gap-x-8 gap-y-1.5 text-mini">
      {masked.length === 0 ? <p className="text-slate-500">No visit is masked in this condition.</p> : null}
      {STAGES.map((stage) => {
        const entries = masked.filter((entry) => entry.visit >= stage.start && entry.visit <= stage.end)
        if (entries.length === 0) return null
        return (
          <div key={stage.stage} className="flex flex-wrap items-baseline gap-x-3 gap-y-0.5">
            <span className="font-medium" style={{ color: PASS_TEXT[stage.passNum] }}>
              {stage.label}
            </span>
            {entries.map((entry) => (
              <span key={entry.visit} className="num whitespace-nowrap text-slate-800">
                <span className="text-slate-500">{visitTag(entry.visit)}</span> {entry.experts.map(expertTag).join(', ')}
              </span>
            ))}
          </div>
        )
      })}
    </div>
  )
}
