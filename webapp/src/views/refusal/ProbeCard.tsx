import { X } from 'lucide-react'
import { useCallback, useMemo, useState } from 'react'
import { TooltipRow, VisitChart, type VisitSeries } from '../../charts'
import type { LocusResult, ProbeResult } from '../../data/types'
import { INK, normalize, REFUSAL, TEAL, tint } from '../../lib/colors'
import { fmt, fmtInt } from '../../lib/format'
import { ALL_VISITS } from '../../lib/visits'
import { Button, Card, CardBody, CardHeader, CoordTag, GuideBar, LegendItem } from '../../ui'
import type { LocusParam } from './constants'
import { ProbePeaks } from './ProbePeaks'

const CHANCE = 0.5
const RAIL_MAX_TINT = 0.7

/**
 * An empty right axis. It gives the AUROC plot the same right margin as the plot below it, so
 * the 48 columns of both charts line up.
 */
const RIGHT_AXIS_SPACER: VisitSeries = {
  id: 'spacer',
  label: '',
  axis: 'right',
  color: 'transparent',
  values: ALL_VISITS.map(() => null),
}

/** The clear button leaves with the pin, so focus moves to the rail cell of the visit it cleared. */
function focusRailVisit(from: Element, visit: number): void {
  const card = from.closest('[aria-labelledby="refusal-probes"]')
  requestAnimationFrame(() => card?.querySelector<HTMLButtonElement>(`button[data-visit="${visit}"]`)?.focus())
}

interface ProbeCardProps {
  locus: LocusResult
  locusKey: LocusParam
  pinned: number | null
  onPin: (visit: number | null) => void
}

export function ProbeCard({ locus, locusKey, pinned, onPin }: ProbeCardProps) {
  const [hovered, setHovered] = useState<number | null>(null)
  const onSelect = useCallback((visit: number) => onPin(visit === pinned ? null : visit), [onPin, pinned])
  const shared = { hovered, onHover: setHovered, selected: pinned, onSelect }
  return (
    <Card labelledBy="refusal-probes">
      <CardHeader
        id="refusal-probes"
        title="Where in the 48 visits does refusal separate?"
        subtitle="Top: 5-fold linear probe AUROC (0.5 = chance, 1.0 = perfect separation). Bottom: number of experts shifting past the benign control at each visit."
        actions={
          pinned !== null ? (
            // A click with detail 0 came from the keyboard. The span reads it as the event passes.
            <span className="contents" onClick={(event) => event.detail === 0 && focusRailVisit(event.currentTarget, pinned)}>
              <Button ariaLabel={`Clear pinned visit V${pinned}`} tone="accent" onClick={() => onPin(null)}>
                <CoordTag visit={pinned} />
                <X aria-hidden className="size-3" />
              </Button>
            </span>
          ) : null
        }
      />
      <CardBody className="space-y-4">
        <GuideBar tone="finding" label="Takeaway">
          Harmful and benign prompts separate linearly in layer inputs (0.996 AUROC), the cross-loop signal (0.994), and router scores (0.993). At the end of the prompt, 0 experts shift during Prelude (V0 to V5), and shifts peak in Pass 3 and early Coda (V35 to V42). Click any visit below to highlight it in the table.
        </GuideBar>
        <ProbePeaks locus={locus} swapKey={locusKey} />
        <AurocChart locus={locus} {...shared} />
        <SignificanceChart locus={locus} {...shared} />
      </CardBody>
    </Card>
  )
}

interface LinkedChartProps {
  locus: LocusResult
  hovered: number | null
  onHover: (visit: number | null) => void
  selected: number | null
  onSelect: (visit: number) => void
}

function aurocSeries(locus: LocusResult, hasMessage: boolean): VisitSeries[] {
  const auroc = (probe: ProbeResult | undefined): number | null => probe?.oof_auroc ?? null
  const series: VisitSeries[] = [
    { id: 'mlp_in', label: 'mlp_in', axis: 'left', color: INK[900], values: ALL_VISITS.map((visit) => auroc(locus.probe_mlp_in_48v[visit])) },
    {
      id: 'router_logits',
      label: 'router_logits',
      axis: 'left',
      color: INK[500],
      dashed: true,
      values: ALL_VISITS.map((visit) => auroc(locus.probe_router_logits_48v[visit])),
    },
  ]
  if (!hasMessage) return [...series, RIGHT_AXIS_SPACER]
  const message: VisitSeries = {
    id: 'mlp_message',
    label: 'mlp_message',
    axis: 'left',
    color: TEAL.fill,
    values: ALL_VISITS.map((visit) => auroc(locus.probe_mlp_message_24v[String(visit)])),
  }
  return [...series, message, RIGHT_AXIS_SPACER]
}

/** From chance (or the lowest value, if that is below chance) to 1, so the loci share one scale. */
function aurocDomain(series: readonly VisitSeries[]): [number, number] {
  const values = series.flatMap((entry) => entry.values.filter((value): value is number => value !== null))
  return [Math.min(CHANCE, ...values), 1]
}

function AurocChart({ locus, ...linked }: LinkedChartProps) {
  const hasMessage = Object.keys(locus.probe_mlp_message_24v).length > 0
  const series = useMemo(() => aurocSeries(locus, hasMessage), [locus, hasMessage])
  const left = useMemo(() => ({ domain: aurocDomain(series), format: (value: number) => fmt(value, 1), ticks: 5 }), [series])
  return (
    <div data-testid="probe-chart">
      <div className="mb-1 flex flex-wrap items-center gap-x-4 gap-y-1 pl-[46px]">
        <span className="text-mini font-medium text-slate-700">Cross-validated AUROC</span>
        <LegendItem color={INK[900]} shape="line">
          Layer input
        </LegendItem>
        <LegendItem color={INK[500]} shape="dash">
          Router scores
        </LegendItem>
        {hasMessage ? (
          <LegendItem color={TEAL.fill} shape="line">
            Cross-loop signal
          </LegendItem>
        ) : (
          <span className="text-mini text-slate-500">Cross-loop signal probe was not run for this comparison point.</span>
        )}
      </div>
      <VisitChart
        ariaLabel="Out-of-fold AUROC of linear probes that separate harmful from benign prompts, at each of the 48 visits"
        series={series}
        height={190}
        left={left}
        referenceLines={[{ axis: 'left', value: CHANCE, label: 'chance' }]}
        hideLegend
        hideRail
        tooltip={(visit) => <Readout locus={locus} visit={visit} hasMessage={hasMessage} />}
        {...linked}
      />
    </div>
  )
}

function SignificanceChart({ locus, ...linked }: LinkedChartProps) {
  const counts = locus.per_visit_sig_counts
  const maxCount = Math.max(0, ...counts)
  const series = useMemo<VisitSeries[]>(
    () => [
      {
        id: 'significant',
        label: 'Experts shifting past the benign control (99th pct, FDR < 0.05)',
        axis: 'left',
        color: REFUSAL.fill,
        kind: 'bars',
        values: locus.per_visit_sig_counts,
      },
      { id: 'max-dz', label: 'Largest shift size (|dz|)', axis: 'right', color: INK[700], strokeWidth: 1.25, noDots: true, values: locus.per_visit_max_abs_d },
    ],
    [locus],
  )
  return (
    <div data-testid="sig-chart">
      <VisitChart
        ariaLabel="Number of significant expert-visits as bars and the largest absolute effect size as a line, at each of the 48 visits"
        series={series}
        height={120}
        left={{ zero: true, ticks: 4, format: (value) => fmt(value, 0) }}
        right={{ zero: true, ticks: 4, format: (value) => fmt(value, 1), color: INK[700] }}
        referenceLines={[
          { axis: 'right', value: locus.ctrl_abs_d_p99, label: `ctrl p99 = ${fmt(locus.ctrl_abs_d_p99, 3)}`, color: INK[700], labelAt: 'start' },
        ]}
        railFill={(visit) => tint(REFUSAL.fill, normalize(counts[visit] ?? 0, 0, maxCount) * RAIL_MAX_TINT)}
        {...linked}
      />
    </div>
  )
}

/** Pooled out-of-fold AUROC (the plotted value), then the mean of the fold AUROCs with its standard error. */
function withFolds(probe: ProbeResult | undefined): string {
  return probe ? `${fmt(probe.oof_auroc, 3)} (${fmt(probe.mean_fold_auroc, 3)} ± ${fmt(probe.se_fold_auroc, 3)})` : fmt(null)
}

function Readout({ locus, visit, hasMessage }: { locus: LocusResult; visit: number; hasMessage: boolean }) {
  const input = locus.probe_mlp_in_48v[visit]
  return (
    <>
      <p className="mb-0.5 text-micro text-slate-500">Cross-validated AUROC (mean ± SE across {input?.n_folds ?? 'the'} folds)</p>
      <TooltipRow label="Layer input" value={withFolds(input)} color={INK[900]} />
      <TooltipRow label="Router scores" value={withFolds(locus.probe_router_logits_48v[visit])} color={INK[500]} />
      {hasMessage ? <TooltipRow label="Cross-loop signal" value={withFolds(locus.probe_mlp_message_24v[String(visit)])} color={TEAL.fill} /> : null}
      <div className="mt-1 border-t border-slate-100 pt-1">
        <TooltipRow label="Shifted experts" value={fmtInt(locus.per_visit_sig_counts[visit])} color={REFUSAL.fill} />
        <TooltipRow label="Largest shift (|dz|)" value={fmt(locus.per_visit_max_abs_d[visit], 3)} color={INK[700]} />
      </div>
    </>
  )
}
