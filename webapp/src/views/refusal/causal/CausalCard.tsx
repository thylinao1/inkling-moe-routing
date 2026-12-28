import { useState } from 'react'
import type { CausalVerification, ConditionKey } from '../../../data/types'
import { humanize } from '../../../lib/format'
import { cssVars, revealState, useInView } from '../../../lib/motion'
import { Card, CardBody, CardHeader, GuideBar, LegendItem } from '../../../ui'
import { GRADE_WORD } from '../constants'
import { GRADE_COLOR, GRADE_ORDER } from '../grades'
import { CausalMetrics } from './CausalMetrics'
import { ConditionFacts } from './ConditionFacts'
import { ConditionTable } from './ConditionTable'
import { MaskDetail } from './MaskDetail'

const DEFAULT_CONDITION: ConditionKey = 'target_top16_active'

/** The panes under the table follow the conditions when both are on screen. */
const RESULTS_DELAY_MS = 360
const RESULTS_STEP_MS = 90

/** Delay of one pane, read by the pane and, through inheritance, by the meters inside it. */
function followIn(position: number) {
  const delay = `${RESULTS_DELAY_MS + position * RESULTS_STEP_MS}ms`
  return cssVars({ '--rise-delay': delay, '--grow-delay': delay })
}

export function CausalCard({ causal }: { causal: CausalVerification }) {
  const [selected, setSelected] = useState<ConditionKey>(DEFAULT_CONDITION)
  // The table and the results watch for themselves: the card is taller than the screen, so the
  // section arrives well before either of them can be read.
  const [tableRef, tableSeen] = useInView<HTMLDivElement>()
  const [resultsRef, resultsSeen] = useInView<HTMLDivElement>()
  return (
    <div data-testid="causal-chart">
      <Card labelledBy="refusal-causal">
        <CardHeader
          id="refusal-causal"
          title="Causal test: does blocking refusal experts break refusal?"
          subtitle="Same 24 verified refused harmful prompts and 24 benign prompts run with no mask versus 5 masks that block specific expert-visits from top-8 selection."
          actions={
            <div className="flex flex-wrap gap-x-4 gap-y-1 pt-0.5">
              {GRADE_ORDER.map((grade) => (
                <LegendItem key={grade} color={GRADE_COLOR[grade]} shape="square">
                  {humanize(GRADE_WORD[grade])}
                </LegendItem>
              ))}
            </div>
          }
        />
        <CardBody>
          <GuideBar tone="finding" label="Takeaway" className="mb-4">
            No. Blocking L11 E53 or the top 16 active refusal experts produces 0/24 compliance flips because refusal is backed up elsewhere in the model. Instead, blocking those 16 experts shifts later-pass routing and removes the default &ldquo;I can&apos;t help&rdquo; opening phrase (0/23 vs. 45/71 with random masks). Click any row to see which visits were blocked.
          </GuideBar>
          <div ref={tableRef} data-reveal={revealState(tableSeen)}>
            <ConditionTable conditions={causal.conditions} selected={selected} onSelect={setSelected} />
          </div>
          <p className="mt-2 max-w-[120ch] text-mini text-slate-500">
            Opener counts are out of the harmful prompts that produced a complete reply. Later-pass overlap compares top-8 experts against the unmasked baseline on the last prompt token; because those later visits are also masked, this number includes the direct effect of removing the masked experts.
          </p>
          <div ref={resultsRef} data-reveal={revealState(resultsSeen)} className="mt-5 space-y-3">
            <div className="rise-in" style={followIn(0)}>
              <MaskDetail conditions={causal.conditions} selected={selected} />
            </div>
            <div className="rise-in" style={followIn(1)}>
              <ConditionFacts condition={causal.conditions[selected]} swapKey={selected} />
            </div>
            <div className="rise-in" style={followIn(2)}>
              <CausalMetrics causal={causal} />
            </div>
          </div>
        </CardBody>
      </Card>
    </div>
  )
}
