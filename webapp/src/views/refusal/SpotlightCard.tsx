import { useMemo } from 'react'
import { PassShareBar } from '../../charts'
import { useBundles } from '../../data/bundles'
import type { ExpertAtlas, LocusResult } from '../../data/types'
import { median } from '../../lib/colors'
import { expertTag, layerTag } from '../../lib/format'
import { coreLayerVisits } from '../../lib/visits'
import { Button, Card, CardBody, CardHeader, GuideBar } from '../../ui'
import { SPOTLIGHT, type LocusParam } from './constants'
import { PassPane, type AtlasState } from './PassPane'

const NEEDS = ['atlas'] as const
const VISITS = coreLayerVisits(SPOTLIGHT.layer)
const TITLE = `${layerTag(SPOTLIGHT.layer)} ${expertTag(SPOTLIGHT.expert)} on the three passes`

function expertAt(atlas: ExpertAtlas, visit: number) {
  return atlas.visits[String(visit)]?.experts.find((entry) => entry.expert === SPOTLIGHT.expert)
}

/** The explanation score of the median expert of a visit, the white point of the atlas score scale. */
function medianAt(atlas: ExpertAtlas, visit: number): number {
  const experts = atlas.visits[String(visit)]?.experts ?? []
  return median(experts.flatMap((entry) => (entry.pos_jev_mean === null ? [] : [entry.pos_jev_mean])))
}

interface SpotlightCardProps {
  locus: LocusResult
  locusKey: LocusParam
}

export function SpotlightCard({ locus, locusKey }: SpotlightCardProps) {
  const bundles = useBundles(NEEDS)
  const atlas = bundles.status === 'ready' ? bundles.data.atlas : null
  const medians = useMemo(() => (atlas ? VISITS.map((visit) => medianAt(atlas, visit)) : null), [atlas])
  // The share of activations by pass belongs to the physical expert, so any of its visits holds it.
  const passShare = atlas ? (expertAt(atlas, VISITS[0])?.pass_share ?? null) : null

  const stateAt = (visit: number, index: number): AtlasState => {
    if (atlas) return { status: 'ready', expert: expertAt(atlas, visit), medianScore: medians?.[index] ?? Number.NaN }
    return { status: bundles.status === 'error' ? 'error' : 'loading' }
  }

  return (
    <div data-testid="spotlight-l11e53">
      <Card labelledBy="refusal-spotlight">
        <CardHeader
          id="refusal-spotlight"
          title={`Top refusal-linked expert: ${TITLE}`}
          subtitle="Shift size and selection rate at the chosen comparison point, alongside the highest-scoring Neuronpedia neuron explanations inside this expert."
          actions={bundles.status === 'error' ? <Button onClick={bundles.retry}>Load explanations again</Button> : null}
        />
        <CardBody className="space-y-4">
          <GuideBar tone="finding" label="Takeaway">
            Across all 48 visits, <span className="num text-slate-900">L11 E53</span> shows the strongest shift toward harmful prompts on all three passes (95% to 98% selection on harmful prompts vs. 38% to 57% on benign prompts). Neuronpedia independently labels its top neurons &ldquo;coercion and force&rdquo; (V11, V23) and &ldquo;asking for help&rdquo; (V35).
          </GuideBar>
          <div className="grid gap-4 lg:grid-cols-3">
            {VISITS.map((visit, index) => (
              <PassPane
                key={visit}
                visit={visit}
                column={index}
                locusKey={locusKey}
                row={locus.top_40_experts.find(
                  (entry) => entry.visit === visit && entry.physical_layer === SPOTLIGHT.layer && entry.expert === SPOTLIGHT.expert,
                )}
                nListed={locus.top_40_experts.length}
                atlas={stateAt(visit, index)}
              />
            ))}
          </div>
          {passShare ? (
            <div className="flex flex-wrap items-center gap-x-4 gap-y-1">
              <span className="text-mini font-bold tracking-[0.02em] text-slate-500 uppercase">Share of this expert's activations by pass</span>
              <PassShareBar shares={passShare} showValues className="max-w-xl min-w-56 flex-1" />
            </div>
          ) : null}
        </CardBody>
      </Card>
    </div>
  )
}
