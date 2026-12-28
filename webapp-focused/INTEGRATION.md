# Neuronpedia Integration Guide: Inkling 2 Mini MoE Routing Modules

Zero-GPU-infra static React/TypeScript components packaged under `src/neuronpedia/` for direct drop-in integration into [`hijohnnylin/neuronpedia`](https://github.com/hijohnnylin/neuronpedia).

## 1. Static Data Assets (Zero GPU, Zero Database Changes)

Host the precomputed static JSON files under `v1/inkling-2-mini/moe/` on the existing Neuronpedia S3 datasets bucket (`neuronpedia-datasets.s3.us-east-1.amazonaws.com`) or any CDN:

- `moe_index_48v.json` (~514 KB gzip, 1.89 MB raw): loaded once by the `/inkling-2-mini` release page. Contains 48-visit summary curves (pooled positive+negative explanation score matching `INKLING_LAYER_SCORES` to `<= 0.0005`, routing spread entropy, and effective active experts) plus a compact searchable index of all `48 x 128 = 6,144` expert-visits.
- `visits/v00.json` .. `visits/v47.json` (~80 KB gzip, ~404 KB raw each): lazy-loaded per visit. Opening ANY of the `147,456` neuron pages at visit `v` fetches at most one static file (shared and cached across all 128 experts at that visit).

Every field is recomputed in `float64` from verified captures and validated by `scripts/verify_neuronpedia_moe_bundle.py` (0 NaN/Inf, exact `flat_index = expert * 1152 + unit` URLs, hub-free lift filtering for co-firing/handoffs, position-0 and synthetic-boilerplate filtering for token triggers, and `null` coherence on unscored/non-anchor visits).

---

## 2. Drop-In 1: `<MoeExpertCard />` at `feature-dashboard.tsx:402`

Upstream `apps/webapp/app/[modelId]/[layer]/[index]/feature-dashboard.tsx` already calls `useMoeNeuronInfo(...)` (lines 118–122) and reserves an empty comment slot at line 402 directly above `<ExplanationsPane />`:

```tsx
{/* === MIXTURE OF EXPERTS */}
{currentNeuron?.modelId === 'inkling-2-mini' &&
  isNeuronLayer &&
  moeInfo.experts && (
    <InklingMoeExpertPane
      visit={Number(currentNeuron.layer)}
      flatIndex={Number(currentNeuron.index)}
      baseUrl="https://neuronpedia-datasets.s3.us-east-1.amazonaws.com/v1/inkling-2-mini/moe"
    />
  )}
```

Where `InklingMoeExpertPane` is a 20-line wrapper around our standalone `useMoeVisitDetail` + `<MoeExpertCard compact />`:

```tsx
import { expertUnitOf, MoeExpertCard, useMoeVisitDetail } from '@/components/moe'
import { useRouter } from 'next/navigation'

export function InklingMoeExpertPane({
  visit,
  flatIndex,
  baseUrl,
}: {
  visit: number
  flatIndex: number
  baseUrl: string
}) {
  const router = useRouter()
  const eu = expertUnitOf(flatIndex)
  const { detail, loading, error } = useMoeVisitDetail(baseUrl, eu ? visit : null)
  if (!eu) return null

  return (
    <div className="mb-2">
      <MoeExpertCard
        visit={visit}
        expert={eu.expert}
        detail={detail?.experts[eu.expert] ?? null}
        loading={loading}
        error={error}
        highlightUnit={eu.unit}
        compact
        onSelectVisit={(nextVisit) =>
          router.push(`/inkling-2-mini/${nextVisit}/${flatIndex}`)
        }
        onSelectExpert={(nextVisit, nextExpert) => {
          const targetUnit = detail?.experts[nextExpert]?.top_pos[0]?.unit ?? 0
          router.push(`/inkling-2-mini/${nextVisit}/${nextExpert * 1152 + targetUnit}`)
        }}
      />
    </div>
  )
}
```

---

## 3. Drop-In 2: 48-Layer Looped Diagram Color-Mode Toggle

`src/neuronpedia/LoopedDiagramWithRouting.tsx` preserves upstream `apps/webapp/app/[modelId]/looped-transformer-diagram.tsx`'s exact Prelude / 3-Pass Staggered Blocks / Coda layout, hover `Inputs From` (amber) / `Outputs To` (sky-700) / same-weights highlighting, and `emerald-300 / white / rose-300` median-centered score scale (`FULL_COLOR_DISTANCE = 0.07`), while adding a 3-mode toggle:

1. **Explanation Score** — matches `INKLING_LAYER_SCORES` (pooled pos+neg mean).
2. **Routing Spread** — exposes the 6-layer block sawtooth (`Spearman rho = -0.69` vs. explanation score in the looped core).
3. **Active Experts** — highlights Layer 17's Pass 1 (`19.6`) and Pass 2 (`27.7`) universal hub collapse vs. Pass 3 expansion (`93.2`).

Clicking any of the 48 visits either navigates to `/inkling-2-mini/{visit}` or selects that visit inside `<MoeExpertExplorer />`.

---

## 4. Drop-In 3: HeadVis-Style `<MoeExpertExplorer />` for `/inkling-2-mini`

Place `<MoeExpertExplorer />` inside `apps/webapp/app/[modelId]/looped-transformers-intro.tsx` or alongside `LoopedAttentionVisualizer` (`looped-attention-visualizer.tsx`), lazily fetching `moe_index_48v.json` via `IntersectionObserver` just like HeadVis:

- **Find Expert By Metric:** 6 cross-visit rankings (`Pass 1 & 2 Hubs`, `Pass 3 Specialists`, `Topic Specialists`, `Refusal-Shifted`, `Highest Theme Coherence`, `Most Active at Visit`) with a Top-N selector (`12 / 24 / 48`) and clickable layer-grouped cells.
- **Global Search across all 6,144 expert-visits:** instant client-side matching across expert IDs (`E53`, `V35 E53`, `L11 E53`), plain-English 1-line summaries, top triggering input/next tokens, top Neuronpedia labels, and topics.
- **Full 48-visit selector** paired with live `<MoeExpertCard />` and direct `neuronpedia.org/inkling-2-mini/{visit}/{flat_index}` neuron links.
