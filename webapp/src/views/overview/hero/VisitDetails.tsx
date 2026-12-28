import { TooltipRow } from '../../../charts'
import type { VisitRecord } from '../../../data/types'
import { INK, POSITIVE } from '../../../lib/colors'
import { fmt, fmtInt } from '../../../lib/format'
import { METRIC_IDS, METRICS, type MetricId } from '../metrics'

/** Marker of a row that is listed but not drawn in the chart. */
const NOT_PLOTTED = INK[200]

interface VisitDetailsProps {
  record: VisitRecord
  /** The metric that is drawn in the chart. */
  plotted: MetricId
}

/** All routing and explanation fields of one visit, for the hover card of the hero chart. */
export function VisitDetails({ record, plotted }: VisitDetailsProps) {
  const hasCoherence = record.s3_intra_coherence !== null
  return (
    <div className="text-mini">
      {METRIC_IDS.flatMap((id) =>
        METRICS[id].lines.map((line) => (
          <TooltipRow
            key={line.field}
            label={line.compact}
            value={fmt(record[line.field], METRICS[id].digits)}
            color={id === plotted ? INK[900] : NOT_PLOTTED}
          />
        )),
      )}
      <TooltipRow label="Unused experts" value={fmtInt(record.n_dead_experts)} color={NOT_PLOTTED} />
      <TooltipRow label="Rare experts (< 0.5% rate)" value={fmtInt(record.n_rare_experts_lt_05pct)} color={NOT_PLOTTED} />
      <div className="mt-1.5 border-t border-slate-100 pt-1.5">
        <TooltipRow label="Positive explanation score" value={fmt(record.s3_pos_jev_mean, 3)} color={POSITIVE.fill} />
        <TooltipRow label="Negative explanation score" value={fmt(record.s3_neg_jev_mean, 3)} color={NOT_PLOTTED} />
        <TooltipRow label="Best explanation score" value={fmt(record.s3_best_jev_mean, 3)} color={NOT_PLOTTED} />
        {hasCoherence ? (
          <>
            <TooltipRow label="Theme coherence within experts" value={fmt(record.s3_intra_coherence, 3)} color={NOT_PLOTTED} />
            <TooltipRow label="Random baseline coherence" value={fmt(record.s3_null_coherence, 3)} color={NOT_PLOTTED} />
          </>
        ) : null}
      </div>
    </div>
  )
}
