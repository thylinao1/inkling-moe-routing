# Inkling 2 Mini: Mixture-of-Experts Routing Explorer

Empirical MoE routing analysis and drop-in static frontend modules for **Inkling 2 Mini** (`thinkingmachines/Inkling-2-Mini`: 24 physical layers, 48 unrolled visits across 3 loop passes, 128 routed experts per visit, top-8 routing, 0 built-in shared experts, 7.08M neurons), designed as a zero-GPU-infrastructure companion to [Neuronpedia](https://www.neuronpedia.org/inkling-2-mini).

- **Live Focused Explorer (Neuronpedia PR Modules):** https://thylinao1.github.io/inkling-moe-routing/
- **Full 4-View Research Dashboard:** https://thylinao1.github.io/inkling-moe-routing/full/
- **Neuronpedia Integration Guide:** [webapp-focused/INTEGRATION.md](webapp-focused/INTEGRATION.md)
- **Full Empirical Report & Caveats:** [FINDINGS.md](FINDINGS.md)

## What Is Included

### 1. Drop-In Neuronpedia Modules (`webapp-focused/src/neuronpedia/`)
Zero GPU or database changes required; served from static chunked JSON (`moe_index_48v.json` + per-visit `visits/v00..v47.json`, ~80 KB gzip per visit):
- **`LoopedDiagramWithRouting.tsx`**: Adds a 3-mode color toggle (`Explanation Score`, `Routing Spread`, `Active Experts`) to Neuronpedia's 48-layer looped diagram, with click-to-inspect across all 48 visits.
- **`MoeExpertExplorer.tsx`**: HeadVis-style `Find Expert By Metric` panel, global cross-visit search across all 6,144 expert-visits, and all-48-visit master-detail explorer with 1-line summaries.
- **`MoeExpertCard.tsx` + `FeatureDashboardPreview.tsx`**: Standalone expert card targeting the `{/* === MIXTURE OF EXPERTS */}` slot in `feature-dashboard.tsx`, showing firing rate, Pass 1/2/3 split, topic affinity, top triggering and next-predicted tokens, co-firing and pass-to-pass handoff partners, and direct Neuronpedia neuron links (`flat_index = expert * 1152 + unit`).

### 2. Headline Empirical Findings ([FINDINGS.md](FINDINGS.md))
- **Exact router formula:** `top-8 = top-k(sigmoid(router_logits) + gate.bias)` (`100.0%` exact match across all 48 visits).
- **Routing spread tracks Neuronpedia's 6-layer explanation-score sawtooth:** Routing entropy anti-correlates with per-visit mean `jev_score` across the 36 looped visits (`Spearman rho = -0.690` against Neuronpedia's pooled pos+neg scores; `-0.681` against positive-pole means).
- **Emergent Layer 17 hubs despite 0 built-in shared experts:** Loop exit `L17` funnels nearly every token through temporary universal hubs on Pass 1 (`19.6` active experts: `E124`, `E111`, `E104`) and Pass 2 (`27.7` active experts: `E124`, `E3`, `E63`), then opens up on Pass 3 (`93.2` active experts), unlocking 102 Pass-3-locked specialists.
- **Refusal diffs and causal masking:** Topic-matched harmful vs. benign prompts separate cleanly before generation starts (led by `L11 E53`, whose top Neuronpedia neurons are `"coercion and force"` and `"asking for help"`), yet blocking the top 16 active refusal experts causes `0/24` compliance flips while eliminating the default `"I can't help"` opener (`0/23` vs. `45/71` under random masks, Fisher `p = 1.26e-8`).

## Repo Layout

- `src/inkling_moe/`, `scripts/`, `tests/`: Extraction, float64 analysis, S3 streaming, bundle export, and raw-parity verification (`scripts/verify_raw_parity.py`, `scripts/verify_neuronpedia_moe_bundle.py`).
- `webapp-focused/`: Focused Neuronpedia PR showcase and standalone components under `src/neuronpedia/`.
- `webapp/`: Full 4-view research dashboard with all statistical tables and controls.
- `data/webapp_bundle/`: Compact verified JSON bundles (`4.58 MB` total) with schema documentation in `data/webapp_bundle/SCHEMA.md`.
- `figures/`: 300-DPI diagnostic plots.

## Local Development

```bash
cd webapp-focused
npm install
npm run build && npm run preview
```

Author: Maksim Silchenko (MSc student, NUS School of Computing).
