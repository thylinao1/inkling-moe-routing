import { useMemo } from 'react'
import { ScoreLegend, TooltipRow, VisitChart, type AxisSpec, type VisitSeries } from '../../charts'
import type { AtlasVisit, ExpertAtlas, LoopOverview } from '../../data/types'
import { median, scoreColor, TEAL } from '../../lib/colors'
import { fmt, fmtInt, fmtPct } from '../../lib/format'
import { ALL_VISITS, coordLabel } from '../../lib/visits'
import { Card, CardBody, CardHeader, CoordTag, cx, GuideBar, Stat, StatCell, StatStrip, Stepper, Swap, TintChip } from '../../ui'

const CHART_HEIGHT = 96
const COHERENCE_DIGITS = 4
const CELL = 'px-3 py-2.5'
const SHARE_AXIS: AxisSpec = { domain: [0, 1], zero: true, ticks: 3, format: (value) => fmtPct(value, 0) }

function nullText(visit: AtlasVisit): string {
  return `${fmt(visit.null_coherence_mean, COHERENCE_DIGITS)} ± ${fmt(visit.null_coherence_std, COHERENCE_DIGITS)}`
}

interface AnchorTooltipProps {
  record: AtlasVisit | undefined
  meanScore: number
}

function AnchorTooltip({ record, meanScore }: AnchorTooltipProps) {
  return (
    <>
      {record ? (
        <>
          <TooltipRow label="Above random (+2 SD)" value={fmtPct(record.frac_experts_above_null_2sd, 1)} color={TEAL.fill} />
          <TooltipRow label="Avg. expert coherence" value={fmt(record.mean_expert_coherence, COHERENCE_DIGITS)} />
          <TooltipRow label="Random baseline (± SD)" value={nullText(record)} />
        </>
      ) : (
        <p className="pb-0.5 text-slate-500">No coherence measurement at this visit</p>
      )}
      <TooltipRow label="Mean explanation score" value={fmt(meanScore, 3)} />
    </>
  )
}

interface AnchorCardProps {
  atlas: ExpertAtlas
  overview: LoopOverview
  anchors: ReadonlySet<number>
  visit: number
  record: AtlasVisit
  onSelect: (visit: number) => void
}

/** The 48 visits with the 16 that carry neuron explanations, and the coherence summary of the selected one. */
export function AnchorCard({ atlas, overview, anchors, visit, record, onSelect }: AnchorCardProps) {
  const scores = useMemo(() => overview.visits_48.map((entry) => entry.s3_pos_jev_mean), [overview])
  const mid = useMemo(() => median(scores), [scores])
  // Experts without scored neurons carry a placeholder coherence of 0 in the visit summaries.
  const unscored = useMemo(() => record.experts.filter((entry) => entry.top_pos.length === 0 && entry.top_neg.length === 0).length, [record])
  const series = useMemo<VisitSeries[]>(
    () => [
      {
        id: 'above-null',
        label: 'Share of experts with a clearer theme than random neuron groups (> 2 SD above random)',
        axis: 'left',
        kind: 'bars',
        color: TEAL.fill,
        values: ALL_VISITS.map((v) => (anchors.has(v) ? (atlas.visits[String(v)]?.frac_experts_above_null_2sd ?? null) : null)),
      },
    ],
    [atlas, anchors],
  )
  const selectAnchor = (next: number): void => {
    if (anchors.has(next)) onSelect(next)
  }
  const position = atlas.anchor_visits.indexOf(visit)
  const previous = atlas.anchor_visits[position - 1]
  const next = atlas.anchor_visits[position + 1]
  const meanScore = scores[visit]

  return (
    <div data-testid="anchor-chart">
      <Card labelledBy="atlas-anchors">
        <CardHeader
          id="atlas-anchors"
          title={`Do the 1,152 neurons inside an expert share one theme? (${atlas.anchor_visits.length} sampled visits)`}
          subtitle="Green bars show the share of experts at each sampled visit (start and end of each 6-layer block) whose neuron explanations cluster more tightly than random groups of 1,152 neurons by over 2 SD."
          actions={
            <Stepper
              label="Visit"
              value={
                // A fixed width keeps the two arrows in place while the coordinate changes.
                <span className="inline-block w-[17ch] text-center">
                  <Swap id={visit}>{coordLabel(visit)}</Swap>
                </span>
              }
              onPrev={previous === undefined ? undefined : () => onSelect(previous)}
              onNext={next === undefined ? undefined : () => onSelect(next)}
              prevLabel={previous === undefined ? undefined : `Visit ${previous}`}
              nextLabel={next === undefined ? undefined : `Visit ${next}`}
            />
          }
        />
        <CardBody>
          <GuideBar tone="finding" label="Takeaway" className="mb-4">
            At every sampled visit, 64.8% to 99.2% of experts share a clearer internal theme than random neuron groups (uncolored visits were not sampled). Click any green bar or colored visit cell to inspect its 128 experts below.
          </GuideBar>
          <VisitChart
            ariaLabel="Share of experts whose theme coherence exceeds the random baseline by more than 2 SD, at the sampled visits"
            height={CHART_HEIGHT}
            series={series}
            left={SHARE_AXIS}
            railEnabled={(v) => anchors.has(v)}
            railFill={(v) => scoreColor(scores[v], mid)}
            selected={visit}
            onSelect={selectAnchor}
            tooltip={(v) => <AnchorTooltip record={atlas.visits[String(v)]} meanScore={scores[v]} />}
          />
          <StatStrip className="mt-3 grid-cols-2 sm:grid-cols-3 lg:grid-cols-5">
            <StatCell className={CELL}>
              <Stat label="Visit" value={<Swap id={visit}><CoordTag visit={visit} /></Swap>} />
            </StatCell>
            <StatCell className={CELL}>
              <Stat label="Avg. expert coherence" value={<Swap id={visit}>{fmt(record.mean_expert_coherence, COHERENCE_DIGITS)}</Swap>} />
            </StatCell>
            <StatCell className={CELL}>
              <Stat label="Random baseline (± SD)" value={<Swap id={visit}>{nullText(record)}</Swap>} />
            </StatCell>
            <StatCell className={CELL}>
              <Stat label="Above random (+2 SD)" value={<Swap id={visit}>{fmtPct(record.frac_experts_above_null_2sd, 1)}</Swap>} />
            </StatCell>
            {/* Five cells: the last one closes the row where the strip has two or three columns. */}
            <StatCell className={cx(CELL, 'col-span-2 lg:col-span-1')}>
              <Stat
                label="Avg. explanation score"
                value={
                  <Swap id={visit}>
                    <TintChip tone={meanScore >= mid ? 'positive' : 'negative'} className="text-sm!">
                      {fmt(meanScore, 3)}
                    </TintChip>
                  </Swap>
                }
              />
            </StatCell>
          </StatStrip>
          <div className="mt-2 flex flex-wrap items-center justify-between gap-x-6 gap-y-1">
            {unscored > 0 ? (
              <p className="text-mini text-slate-500">
                <span className="num">{fmtInt(unscored)}</span> of <span className="num">{fmtInt(record.experts.length)}</span> experts have no scored neurons at this visit. The
                mean and the share above count them with a coherence of 0.
              </p>
            ) : null}
            <ScoreLegend median={mid} of="the median visit" className="ml-auto" />
          </div>
        </CardBody>
      </Card>
    </div>
  )
}
