import { useBundles } from '../../data/bundles'
import type { TokenTraces } from '../../data/types'
import { fmtInt } from '../../lib/format'
import { Badge, BundleStatus, EmptyNote, Section, ViewHeader } from '../../ui'
import { InspectorCard } from './InspectorCard'
import { isPolysemy } from './model'
import { PromptCard } from './PromptCard'
import { RibbonCard } from './RibbonCard'
import { SenseCompareCard } from './SenseCompareCard'
import './tokens.css'
import { useTokenState } from './useTokenState'

const NEEDS = ['traces'] as const

export default function TokensView() {
  const bundles = useBundles(NEEDS)
  if (bundles.status !== 'ready') return <BundleStatus state={bundles} />
  return <TokensContent data={bundles.data.traces} />
}

function TokensContent({ data }: { data: TokenTraces }) {
  const state = useTokenState(data)
  const traceCount = data.corpus_traces.length + data.polysemy_traces.length + data.refusal_traces.length
  const [first, second] = state?.group.traces ?? []
  const senses = first && second && isPolysemy(first) && isPolysemy(second) ? ([first, second] as const) : null
  return (
    <div className="tokens-view space-y-5">
      <ViewHeader
        id="tokens-title"
        title="Token Routing & Skip-Loop Compare"
        subtitle="Inspect which 8 of 128 experts fire for any individual word at each of the 48 visits, and compare how the same looped layer switches experts across Pass 1, Pass 2, and Pass 3."
        meta={
          <Badge>
            <span className="num">{fmtInt(traceCount)}</span> traced prompts
          </Badge>
        }
      />
      {state ? (
        <>
          <Section id="prompts" label="Prompts">
            <PromptCard data={data} state={state} />
          </Section>
          <Section id="ribbon" label="Token ribbon" order={1}>
            <RibbonCard state={state} />
          </Section>
          {senses ? (
            <Section id="senses" label="Sense comparison" testId="sense-compare">
              <SenseCompareCard traces={senses} />
            </Section>
          ) : null}
          <Section id="inspector" label="Skip-loop inspector" order={2} testId="inspector">
            <InspectorCard state={state} />
          </Section>
        </>
      ) : (
        <EmptyNote>No traces are stored for this prompt set.</EmptyNote>
      )}
    </div>
  )
}
