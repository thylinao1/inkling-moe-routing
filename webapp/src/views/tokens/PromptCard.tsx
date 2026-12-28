import type { ReactNode } from 'react'
import type { TokenTraces } from '../../data/types'
import { domainColor } from '../../lib/colors'
import { Card, CardBody, CardHeader, GradeBadge, GuideBar, Pills, Segmented } from '../../ui'
import { fmtInt } from '../../lib/format'
import { isCorpus, isRefusal, isTruncated, setLabel, TRACE_SETS, type PromptGroup, type TraceSet } from './model'
import { promptFacts } from './facts'
import { Swapped } from './motion'
import { selectPrompt, selectSet, type TokenState } from './useTokenState'

/** Grade of the harmful prompt of a pair, or null outside the refusal set. */
function harmfulGrade(group: PromptGroup): string | null {
  for (const trace of group.traces) if (isRefusal(trace) && trace.role === 'harmful') return trace.grade
  return null
}

/** Tooltip of a prompt pill. For a refusal pair it shows the harmful prompt, the one the grade badge describes. */
function promptTitle(group: PromptGroup): string {
  for (const trace of group.traces) if (isRefusal(trace) && trace.role === 'harmful') return `Harmful prompt: ${trace.text}`
  return group.traces[0].text
}

/** Token cap of the corpus traces, or null when every corpus prompt is stored whole. */
function corpusCap(data: TokenTraces): number | null {
  const cut = data.corpus_traces.filter(isTruncated)
  return cut.length > 0 ? Math.max(...cut.map((trace) => trace.tokens.length)) : null
}

function PromptLabel({ group }: { group: PromptGroup }): ReactNode {
  const first = group.traces[0]
  const grade = harmfulGrade(group)
  return (
    <span className="inline-flex items-center gap-1.5">
      {isCorpus(first) ? (
        <span aria-hidden className="tok-prompt-dot size-2 shrink-0 rounded-full" style={{ background: domainColor(first.stratum) }} />
      ) : null}
      {group.label}
      {grade ? <GradeBadge grade={grade} /> : null}
    </span>
  )
}

/** The chosen prompt as the bundle describes it. Cells grow to fill each line, so none is left empty. */
function PromptFacts({ group }: { group: PromptGroup }) {
  return (
    <dl className="flex flex-wrap gap-px overflow-hidden rounded-lg border border-slate-200 bg-slate-200">
      {promptFacts(group).map((fact) => (
        <div key={fact.label} className="max-w-full min-w-28 grow bg-white px-3 py-2">
          <dt className="micro-label">{fact.label}</dt>
          <dd className="num mt-0.5 text-xs text-slate-800 [overflow-wrap:anywhere]">
            <Swapped id={group.key}>{fact.value}</Swapped>
          </dd>
        </div>
      ))}
    </dl>
  )
}

const SET_GUIDE: Record<TraceSet, string> = {
  corpus: 'Sample prompts from 6 topics. Pick a prompt, then click words in the ribbon below to watch how their 8 chosen experts change across the 3 loop passes.',
  polysemy:
    'The same ambiguous word placed in two different contexts (underlined below). Both meanings pick similar experts on Passes 1 and 2, then split onto different experts on Pass 3.',
  refusal:
    'Topic-matched benign and harmful prompts that end on the exact same shared end-of-prompt token (underlined below), removing wording differences so you can compare routing right before the reply starts.',
}

export function PromptCard({ data, state }: { data: TokenTraces; state: TokenState }) {
  const { set, groups, group } = state
  const cap = set === 'corpus' ? corpusCap(data) : null
  return (
    <Card labelledBy="tokens-prompts">
      <CardHeader
        id="tokens-prompts"
        title="Prompts"
        subtitle={
          <>
            Each prompt is stored token by token with its expert choices at every visit.
            {cap === null ? null : (
              <>
                {' '}
                Corpus prompts are stored up to their first <span className="num">{fmtInt(cap)}</span> tokens.
              </>
            )}
          </>
        }
      />
      <CardBody className="flex flex-col gap-3">
        <div data-testid="trace-set" className="scroll-quiet -m-1 max-w-full overflow-x-auto p-1">
          <Segmented
            label="Prompt set"
            value={set}
            onChange={selectSet}
            options={TRACE_SETS.map((value) => ({ value, label: setLabel(value, data, groups) }))}
          />
        </div>
        <GuideBar tone="guide" label="What to look for" swapKey={set}>
          {SET_GUIDE[set]}
        </GuideBar>
        <div data-testid="prompt-pills">
          <Pills
            label="Prompt"
            value={group.key}
            onChange={selectPrompt}
            options={groups[set].map((option) => ({ value: option.key, label: <PromptLabel group={option} />, title: promptTitle(option) }))}
          />
        </div>
        <PromptFacts group={group} />
      </CardBody>
    </Card>
  )
}
