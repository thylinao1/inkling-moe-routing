import { useMemo } from 'react'
import { useBundles } from '../../data/bundles'
import { layerTag } from '../../lib/format'
import { lastInputWasKeyboard, revealState, useInView } from '../../lib/motion'
import { CORE_LAYER_LIST, coreLayerVisits, stageOf, STAGES, visitInfo } from '../../lib/visits'
import { Card, CardBody, CardHeader, GuideBar, Pills, Segmented, Stepper } from '../../ui'
import { explainedLayers } from './columns'
import { EntropyStrip } from './EntropyStrip'
import { LoopColumns } from './LoopColumns'
import { Swapped, useSettled } from './motion'
import { SelectedToken } from './SelectedToken'
import { StageColumns } from './StageColumns'
import { selectLayer, selectStage, useInspectorParams, type StageMode, type TokenState } from './useTokenState'

const ATLAS = ['atlas'] as const

const STAGE_OPTIONS: readonly { value: StageMode; label: string }[] = [
  { value: 'loop', label: 'Looped layers' },
  { value: 'prelude', label: 'Prelude' },
  { value: 'coda', label: 'Coda' },
]

const SUBTITLE: Record<StageMode, string> = {
  loop: 'The 8 chosen experts for the selected token on Pass 1, Pass 2, and Pass 3 of one looped layer (same physical weights on all three passes).',
  prelude: 'The 8 chosen experts for the selected token across the 6 prelude visits (V0 to V5) before entering the loop.',
  coda: 'The 8 chosen experts for the selected token across the 6 coda visits (V42 to V47) after exiting the loop.',
}

function stageVisits(stage: Exclude<StageMode, 'loop'>): number[] {
  const span = STAGES.find((candidate) => candidate.stage === stage)
  return span ? Array.from({ length: span.end - span.start + 1 }, (_, index) => span.start + index) : []
}

/** Moves the inspector to the layer or stage that a visit belongs to. */
function selectVisit(visit: number): void {
  const info = visitInfo(visit)
  if (info.isCore) selectLayer(info.physicalLayer)
  else selectStage(stageOf(visit).stage === 'coda' ? 'coda' : 'prelude')
}

/** The looped layer at `offset` from this one, or undefined at the ends of the loop. */
function neighbour(layer: number, offset: number): number | undefined {
  return CORE_LAYER_LIST.find((candidate) => candidate === layer + offset)
}

function LayerPills({ layer, explained }: { layer: number; explained: readonly number[] }) {
  const previous = neighbour(layer, -1)
  const next = neighbour(layer, 1)
  return (
    <div className="flex flex-wrap items-center gap-x-4 gap-y-2.5">
      <Stepper
        label="Looped layer"
        value={layerTag(layer)}
        onPrev={previous === undefined ? undefined : () => selectLayer(previous)}
        onNext={next === undefined ? undefined : () => selectLayer(next)}
        prevLabel={previous === undefined ? undefined : `Layer ${layerTag(previous)}`}
        nextLabel={next === undefined ? undefined : `Layer ${layerTag(next)}`}
        testId="layer-stepper"
      />
      <Pills
        label="Looped layer"
        value={layer}
        onChange={selectLayer}
        options={CORE_LAYER_LIST.map((value) => {
          const marked = explained.includes(value)
          return {
            value,
            ariaLabel: marked ? `${layerTag(value)}, Neuronpedia explanations available` : layerTag(value),
            label: (
              <span className="num inline-flex items-center gap-1.5">
                {layerTag(value)}
                {marked ? <span aria-hidden className="size-1.5 rounded-full bg-current opacity-60" /> : null}
              </span>
            ),
          }
        })}
      />
      {explained.length > 0 ? (
        <span className="inline-flex items-center gap-1.5 text-mini text-slate-500">
          <span aria-hidden className="size-1.5 rounded-full bg-slate-400" />
          Neuronpedia explanations available on all 3 passes
        </span>
      ) : null}
    </div>
  )
}

export function InspectorCard({ state }: { state: TokenState }) {
  const { trace, token } = state
  const { layer, stage } = useInspectorParams()
  const atlasState = useBundles(ATLAS)
  const atlas = atlasState.status === 'ready' ? atlasState.data.atlas : null
  const explained = useMemo(() => explainedLayers(atlas), [atlas])
  const visits = useMemo(() => (stage === 'loop' ? coreLayerVisits(layer) : stageVisits(stage)), [stage, layer])
  const [columnsRef, seen] = useInView<HTMLDivElement>()
  const settled = useSettled(`${trace.id}:${token}:${stage}:${layer}`, seen)
  return (
    <Card labelledBy="tokens-inspector">
      <CardHeader
        id="tokens-inspector"
        title="Skip-loop inspector"
        subtitle={<Swapped id={stage}>{SUBTITLE[stage]}</Swapped>}
        actions={<Segmented label="Part of the model" value={stage} onChange={selectStage} options={STAGE_OPTIONS} />}
      />
      <CardBody>
        <SelectedToken state={state} />
        <EntropyStrip trace={trace} token={token} highlight={visits} labelled={stage === 'loop'} onSelect={selectVisit} />
        {/* Its own reveal: the columns can be below the fold when the card is first seen. */}
        <div ref={columnsRef} data-reveal={revealState(seen)} data-settled={settled} data-instant={lastInputWasKeyboard()} className="mt-4">
          <Swapped id={stage} as="div">
            {stage === 'loop' ? (
              <>
                <LayerPills layer={layer} explained={explained} />
                <GuideBar tone="guide" label="How to read" className="mt-3">
                  Curved lines connect experts kept across passes; hover any expert row to trace it. Each expert holds 1,152 neurons, so the label shown under an expert is only its single highest-scoring Neuronpedia neuron (click the expert ID to see its full profile in Expert Atlas).
                </GuideBar>
                <LoopColumns trace={trace} token={token} layer={layer} atlas={atlas} explained={explained} settled={settled} />
              </>
            ) : (
              <StageColumns trace={trace} token={token} visits={visits} atlas={atlas} />
            )}
          </Swapped>
          {atlasState.status === 'error' ? (
            <p className="mt-1 text-mini text-slate-500">
              Neuronpedia explanations could not be loaded.{' '}
              <button type="button" onClick={atlasState.retry} className="tx font-medium text-sky-700 underline-offset-2 hover:underline">
                Load again
              </button>
            </p>
          ) : null}
        </div>
      </CardBody>
    </Card>
  )
}
