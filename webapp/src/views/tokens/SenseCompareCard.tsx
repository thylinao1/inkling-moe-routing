import { useMemo } from 'react'
import { Meter, TooltipRow, VisitChart, type VisitSeries } from '../../charts'
import { useBundles } from '../../data/bundles'
import type { CiStat, PolysemyControls, PolysemyTrace, Stage } from '../../data/types'
import { INK, PASS, PASS_TEXT } from '../../lib/colors'
import { fmt, fmtCi, fmtInt, fmtP } from '../../lib/format'
import { cssVars } from '../../lib/motion'
import { Button, Card, CardBody, CardHeader, GuideBar, Skeleton, StatCell, StatStrip } from '../../ui'
import { Swapped } from './motion'
import { senseOverlap, stageMeans, type StageMean } from './sense'

const NEEDS = ['parity'] as const
const PAIR_COLOR = INK[400]
const STUDY_COLOR = INK[900]
/** First view: the stages fill in the order in which the model runs them. */
const STAGE_DELAY = 70

/** The stage summary of the controls bundle that matches each stage of the rail. */
const STUDY_FIELD: Record<Stage, keyof Pick<PolysemyControls, 'prelude_jaccard' | 'pass1_jaccard' | 'pass2_jaccard' | 'pass3_jaccard' | 'coda_jaccard'>> = {
  prelude: 'prelude_jaccard',
  pass_1: 'pass1_jaccard',
  pass_2: 'pass2_jaccard',
  pass_3: 'pass3_jaccard',
  coda: 'coda_jaccard',
}

interface SenseCompareCardProps {
  /** The two sense prompts of one word. */
  traces: readonly [PolysemyTrace, PolysemyTrace]
}

/**
 * Polysemy mode only. Routing overlap of the target word between its two senses: the open
 * pair, computed from its traces, beside the stage means of all pairs in the study.
 */
export function SenseCompareCard({ traces }: SenseCompareCardProps) {
  const [first, second] = traces
  const word = first.target_word
  const perVisit = useMemo(() => senseOverlap(first, second), [first, second])
  const stages = useMemo(() => stageMeans(perVisit), [perVisit])
  const parity = useBundles(NEEDS)
  const study = parity.status === 'ready' ? parity.data.parity.polysemy_controls : null

  const series = useMemo<VisitSeries[]>(() => {
    const pair: VisitSeries = { id: 'pair', label: `The ${word} pair`, axis: 'left', values: perVisit, color: PAIR_COLOR, strokeWidth: 1.25 }
    if (!study) return [pair]
    return [
      pair,
      { id: 'study', label: `Mean of ${fmtInt(study.n_pairs)} pairs`, axis: 'left', values: study.per_visit_diff_sense_jaccard, color: STUDY_COLOR, strokeWidth: 2, noDots: true },
    ]
  }, [perVisit, study, word])

  return (
    <Card labelledBy="tokens-sense">
      <CardHeader
        id="tokens-sense"
        title="When does the router separate the two meanings of the same word?"
        subtitle={
          <>
            Share of the 8 chosen experts shared between the two meanings of <span className="num text-slate-700">{word}</span> at each visit (lower means the two meanings pick different experts), beside the average of all studied pairs.
          </>
        }
        actions={parity.status === 'error' ? <Button onClick={parity.retry}>Load the study means again</Button> : null}
      />
      <CardBody>
        <GuideBar tone="finding" label="Takeaway" className="mb-4">
          The router separates the two meanings specifically on Pass 3. Across all 25 word pairs, expert overlap barely changes from Pass 1 to Pass 2, then drops on Pass 3 as each meaning routes to different experts.
        </GuideBar>
        <StatStrip className="grid-cols-2 sm:grid-cols-5">
          {stages.map((stage, index) => (
            <StageCell key={stage.span.stage} order={index} stage={stage} word={word} study={study} pending={parity.status === 'loading'} />
          ))}
        </StatStrip>
        <div className="mt-4">
          <VisitChart
            ariaLabel={`Top-8 Jaccard between the two senses of ${word} at each of the 48 visits`}
            series={series}
            height={132}
            left={{ zero: true, ticks: 4, format: (value) => fmt(value, 1) }}
            tooltip={(visit) => (
              <>
                <TooltipRow label={`The ${word} pair`} value={fmt(perVisit[visit], 3)} color={PAIR_COLOR} />
                {study ? (
                  <TooltipRow label={`Mean of ${fmtInt(study.n_pairs)} pairs`} value={fmt(study.per_visit_diff_sense_jaccard[visit], 3)} color={STUDY_COLOR} />
                ) : null}
              </>
            )}
          />
        </div>
        {study ? (
          <p className="mt-2 text-mini text-slate-500">
            Paired Wilcoxon over the <span className="num">{fmtInt(study.n_pairs)}</span> pairs: pass 1 against pass 2, p ={' '}
            <span className="num text-slate-700">{fmtP(study.wilcoxon_p1_vs_p2)}</span>; pass 1 against pass 3, p ={' '}
            <span className="num text-slate-700">{fmtP(study.wilcoxon_p1_vs_p3)}</span>. One pair is a single example and can differ from the mean.
          </p>
        ) : null}
      </CardBody>
    </Card>
  )
}

interface StageCellProps {
  /** Position in the strip. */
  order: number
  stage: StageMean
  word: string
  study: PolysemyControls | null
  pending: boolean
}

function StageCell({ order, stage, word, study, pending }: StageCellProps) {
  const stat: CiStat | null = study ? study[STUDY_FIELD[stage.span.stage]] : null
  const { passNum, label } = stage.span
  return (
    <StatCell>
      <div style={cssVars({ '--grow-delay': `${order * STAGE_DELAY}ms` })}>
        <div className="text-mini font-medium" style={{ color: passNum === 0 ? INK[500] : PASS_TEXT[passNum] }}>
          {label}
        </div>
        {stat ? (
          <>
            <div className="num mt-0.5 text-base font-semibold tracking-[-0.02em] text-slate-900">{fmt(stat.mean, 3)}</div>
            <div className="num text-mini text-slate-500">{fmtCi([stat.ci_lo, stat.ci_hi])}</div>
            <Meter value={stat.mean} color={PASS[passNum]} height={3} className="mt-1.5 w-full" />
          </>
        ) : pending ? (
          <Skeleton className="mt-1 h-9 w-24" />
        ) : (
          <div className="mt-0.5 h-9 text-mini text-slate-500">Study mean not loaded</div>
        )}
        <div className="mt-2 flex items-baseline justify-between gap-2 border-t border-slate-100 pt-1.5 text-mini text-slate-500">
          <span>
            <span className="num">{word}</span> pair
          </span>
          <Swapped id={word} className="num inline-block font-medium text-slate-800">
            {fmt(stage.value, 3)}
          </Swapped>
        </div>
        {stage.value === null ? null : <Meter value={stage.value} color={PAIR_COLOR} height={3} className="mt-1 w-full" />}
      </div>
    </StatCell>
  )
}
