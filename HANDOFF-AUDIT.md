# Part 1 Audit & Part 2 Plan Verification — Inkling 2 Mini Neuronpedia MoE PR

- **Timestamp:** `2026-12-28 10:35 +08`
- **Repo / HEAD:** `/Users/maksimsilchenko/Developer/inkling-moe-routing` (`main` @ `6fc4c74`)
- **Scope Audited:** `src/inkling_moe/`, `scripts/` (`part1_extract_routing.py`, `part2_refusal_extract.py`, `part2_causal_ablation.py`, `stream_s3_atlas.py`, `analyze_and_export.py`, `verify_raw_parity.py`), `tests/`, raw arrays under `data/raw/`, derived bundles under `data/webapp_bundle/`, untracked `webapp-focused/`, and upstream `hijohnnylin/neuronpedia` source files.

---

## 1. Least Favorable Read (What the Evidence Actually Carries)

1. **Core GPU arrays and headline statistics are clean, with no rerun required:** Slot conservation (`sum_e count(v,e) == 8 * 77,069` at all 48 visits), `cooc_counts` diagonal equality (`diag == visit_expert_top8`), `handoff_counts` row/column conservation (`8 * src/dst`), `in_tok_exp_top8` / `next_tok_exp_top8` slot conservation, `float64` p-values, and Part 2 causal invariants (`0/24` compliance flips, `0` mask leaks, `0` earlier-pass mismatches, bit-for-bit restoration) all recompute identically from raw `.npz`/`.jsonl` files.
2. **Real data, confounder, and UI defects would have polluted a Neuronpedia PR if shipped unfixed:**
   - Five S3-dormant anchor experts (`V17 E1/E24/E125`, `V29 E24/E125`) leaked placeholder `intra_coherence = 0.0` and `coherence_z_vs_null = -92.26 / -89.22` into `anchor_expert_semantics.json` and `expert_atlas.json`, biasing visit-level mean coherence (`V17: 0.2997` vs. true scored `0.3069`; `V29: 0.3000` vs. `0.3048`).
   - All `41` corpus-inactive expert-visits (`activation_rate == 0`) were tagged `dominant_domain = "prose"` and `effective_domains = 6.0` because `np.argmax([0,0,0,0,0,0]) == 0`.
   - Two hidden token-trigger confounders exist in `in_tok_exp_top8` / `next_tok_exp_top8`: (a) 6 position-0 prompt-prefix tokens (`'Problem'`, `'User'`, `'Context'`, `'#'`, `'Track'`, `'--'` with `50%-100%` position-0 fraction) falsely tie start-of-sequence routing (`V35 E80/E64/E2`) to prompt header words; (b) 26 synthetic puzzle boilerplate tokens from the 40 `synthetic_nhop_lookup` prompts (`' transfers'`, `' carefully'`, `' whatever'`, `' ultimately'`, `' carried'`, `'Question'`, `'Answer'`, etc.) dominate the top-250 vocabulary and pollute unrelated experts (`V35 E53`, `V35 E2`).
   - Raw co-activation `P(j|i)` at hub layers (`V17`, `V29`) trivially returns universal hubs (`E124`, `E111`, `E104`, `E003`) at `lift ~ 1.00`.
   - `webapp-focused/` contains a stale filter bug (`ExpertBrowserCard.tsx:71-100` filters by `filter` instead of `activeFilter`, returning 0 rows when switching from a looped visit with `Pass-locked` active to Prelude/Coda), single-neuron subtitle mislabeling (`V35 E2` displays `"Baha'i Faith"`), per-expert rescaled topic bars, a bag-of-words diff in `RefusalTestCard.tsx`, a `types.ts` field mismatch (`category` vs. `text`), and a hardcoded `http://localhost:4183/#/overview` link in `NotesDrawer.tsx`.
3. **Eager bf16 parity (`MEASURED`, Dec 29 06:12 SGT):** `inkling_p0_bf16_parity` completed on Colab RTX PRO 6000 Blackwell (`95.0 GB`), synced to `data/raw/part0/part0_parity_eager_bf16.npz`, and verified tight agreement (`mean_48v_rl_cos = 0.999854`, `top-8 overlap = 0.9775`, `top-1 match = 0.9721` weight / `0.9743` selection, `|Δp12_jacc| = 0.00074`). During merge we caught and fixed an order-dependence bug in `scripts/analyze_part0_parity.py`: PyTorch eager returns unsorted top-8 indices, so naive `ei[:, 0]` comparison emitted a bogus `0.1401` (`~1/8`); fixed to order-invariant `argmax(ew)` + expert-aligned weight diffs + unit test.

---

## 2. Deterministic Preflight & Raw-Artifact Parity

- `.venv/bin/ruff check src tests scripts/`: **PASSED** (0 errors).
- `PYTHONPATH=src .venv/bin/pytest -v`: **PASSED** (11/11).
- `PYTHONPATH=src .venv/bin/python scripts/verify_raw_parity.py`: **PASSED** (all 5 bundles, `4.58 MB`, 0 NaN/Inf, exact `float64` parity).
- `python3 ~/Developer/_research-hub/verify_eval_invariants.py --json-dir data/webapp_bundle`: **PASSED** (0 errors, 0 warnings).
- `webapp-focused` `npm run typecheck` & `npm run lint:copy`: **PASSED** (before upgrades).
- Independent raw `.npz` conservation audit:
  - `diag(cooc_counts[v]) == visit_expert_top8[v]` across all 48 visits: **EXACT**.
  - `handoff_counts` row sums `== 8 * top8[src]` and column sums `== 8 * top8[dst]` across all 12x2 transitions: **EXACT**.
  - `in_tok_exp_top8` / `next_tok_exp_top8` row sums `== 8 * in_tok_totals / next_tok_totals` across all 48 visits: **EXACT**.
  - Inkling 2 Mini ByteLevel BPE decode against all `3,354` GPU-decoded tokens in `part1_showcase_traces.json`: **0 mismatches**.
  - Part 2 full `6,144` expert-visit `refusal_dz` & `ctrl_abs_d_p99 = 0.7302` recomputation from `part2_refusal_tensors.npz`: **exact `1e-12` parity** (`441` experts pass `q < 0.05 & |dz| > ctrl_p99`).
  - `gate_bias` across all 24 physical layers in `router_controller_weights.npz`: shape `(24, 128)`, all finite, range `[-0.9773, +0.1003]`.

---

## 3. Frontier-Lab & Upstream Setup Diff (Full Sources Inspected)

Full primary sources read:
1. **`hijohnnylin/neuronpedia`** (`feature-dashboard.tsx`, `looped-transformer-diagram.tsx`, `looped-score-scale.tsx`, `inkling-layer-scores.ts`, `looped-transformers.ts`, `moe-neurons.ts`, `use-moe-neuron-info.ts`, `model-head-metrics-pane.tsx`, `looped-transformers-intro.tsx`, `looped-transformers.mdx`).
2. **Anthropic HeadVis** (`transformer-circuits.pub/2026/headvis/index.html`, Luger, Kamath et al., May 2026).
3. **Goodfire** (`goodfire.com/research/interpreting-inkling-2-mini`, Lee et al., Nov 2026).
4. **AI2 OLMoE** (`arxiv.org/html/2409.02060v1` §5 MoE Analysis, Muennighoff et al.).

Side-by-side divergences & verdicts:
- **Upstream `INKLING_LAYER_SCORES` uses pooled pos+neg `jev_score` (Better-Setup Upgrade -> Adopt):** Upstream `inkling-layer-scores.ts` matches our pooled `(pos_sum + neg_sum)/(pos_n + neg_n)` to `max abs diff = 0.00049` (exact 3-decimal match across all 48 visits; `core36 Spearman rho = -0.6903` vs. `-0.6811` pos-only). Our diagram will default `Explanation Score` to the exact upstream pooled values and `emerald-300 / white / rose-300` scale around median `0.3905` (`FULL_COLOR_DISTANCE = 0.07`).
- **Upstream `feature-dashboard.tsx:402` has an empty `{/* === MIXTURE OF EXPERTS */}` slot & `useMoeNeuronInfo` hook (Better-Setup Upgrade -> Adopt):** `useMoeNeuronInfo` already parses `meta.json` into `{ experts: { numExperts: 128, expertWidth: 1152 }, loop }`. Our `<MoeExpertCard />` and `INTEGRATION.md` will target that exact slot and hook contract.
- **Upstream HeadVis lazy-loads detail per unit after a compact global index (Better-Setup Upgrade -> Adopt):** `LoopedAttentionVisualizer` / `ModelHeadMetricsPane` loads lightweight metrics up front for `"Find Head By Metric"` and fetches per-unit detail on demand. Splitting our bundle into one compact `moe_index_48v.json` + 48 small `visits/v{00..47}.json` chunks (~40 KB/visit) mirrors Neuronpedia's static-S3 design cleanly.
- **OLMoE §5.2 raw co-activation `P(j|i)` fails under Inkling's emergent hubs (Intentional Justified Difference -> Upgrade):** OLMoE uses load-balancing loss so no 99.97% hubs exist. In Inkling 2 Mini (`n_shared_experts = 0`), Layer 17 hubs (`E124 = 99.97%`, `E003 = 99.97%`) saturate raw `P(j|i)`. Ranking co-firing and handoffs by KL contribution `P(j|i) * log2(P(j|i) / P(j))` with `count >= 25, P(j|i) >= 0.05, lift >= 1.2` cleanly eliminates hubs while retaining high-frequency, selective partners.
- **OLMoE §5.4 vocabulary specialization & Goodfire L17 cross-loop alignment (Documented Convergence):** OLMoE displays both input-token and next-token triggers per expert (adopted in `<MoeExpertCard />` with our position-0 and synthetic-boilerplate filters). Goodfire independently found outlier `d_2027` peaking at 1-indexed Layer 18 (`L17`) on Passes 1–2 and clearing on Pass 3, structurally matching our `L17` hub collapse and Pass-3 dissolution.

---

## 4. Ranked Audit Findings & Fixes

| Sev | Location | Issue | Fix Applied / Planned |
|---|---|---|---|
| **High** | `scripts/stream_s3_atlas.py:257-274` | Dormant S3 experts (`n_emb < 2`, 5 anchor entries) emitted `intra_coherence = 0.0`, `coherence_z_vs_null = -92.26 / -89.22`, biasing visit means. | Emit `None` when `n_emb < 2`, compute visit summary over scored experts only, update cached anchor JSON & add unit test. |
| **High** | `src/inkling_moe/metrics.py:233` / `expert_atlas.json` | Zero-activation experts (`41/6,144`) received `dominant_domain = "prose"`, `effective_domains = 6.0`. | Emit `dominant_domain: null` and `effective_domains: null` whenever `activation_rate == 0` in the new 48-visit bundle; verify via parity checker. |
| **High** | `part1_aggregates.npz` (`in_tok_exp_top8`, `cooc_counts`) | Position-0 prompt-prefix tokens (`6` slots, `pos0_frac >= 0.5`) and `synthetic_nhop_lookup` template boilerplate (`26` slots) confound input/next triggers; raw `P(j|i)` is swamped by universal hubs. | Exclude `pos0_frac >= 0.5` (input) and `nhop`-concentrated boilerplate (`219` clean input / `220` clean next slots); rank triggers & co-firing/handoffs by `rate * log2(lift)` with count/lift guards. |
| **High** | `webapp-focused/src/components/ExpertBrowserCard.tsx:41,71-100,333` | Stale `filter` vs. `activeFilter` bug yields 0 rows on Prelude/Coda; single-neuron subtitle (`V35 E2` -> `"Baha'i Faith"`); per-expert rescaled topic bars. | Replaced by modular `<MoeExpertCard />` + `MoeExpertExplorer` using fixed symmetric topic scale, verified 1-line SoCLaaS summaries, and clean filter reset. |
| **High** | `analyze_and_export.py` / `LoopPatternsCard.tsx` | Used positive-only `s3_pos_jev_mean` instead of upstream Neuronpedia's pooled pos+neg `INKLING_LAYER_SCORES`. | Store both `pooled_jev_mean` (matching upstream `0.00049` max diff) and `pos_jev_mean`; use exact upstream pooled scale in `LoopedDiagramWithRouting`. |
| **Medium** | `webapp-focused/src/components/NotesDrawer.tsx:99`, `RefusalTestCard.tsx:9`, `WordRoutingCard.tsx:260`, `types.ts:461`, `lint-copy.mjs` | Hardcoded `localhost:4183` URL; bag-of-words diff without punctuation/order; missing amber churn legend; `overrefused_benign_examples.category` type mismatch; incomplete copy-lint banned/jargon list. | Make companion link env-configurable (hidden if unset); upgrade to LCS word diff; add churn legend + all-48 summaries; fix TS type; expand `lint-copy.mjs` banned + jargon guards. |
| **High** | `scripts/analyze_part0_parity.py:74,87` | Assumed `ei[:, 0]` is sorted descending and `ew` slots align across backends; PyTorch eager returns unsorted top-8 indices, causing a bogus `top1_match = 0.1401` (`~1/8`) and misaligned `ew_max_abs`. | Switched to order-invariant `top1_by_weight` (`argmax(ew)`), added `top1_sel_match` (`argmax(sigmoid(rl) + gate_bias)`), scattered `ew` onto dense expert indices before diffing, and added permutation-invariance test in `tests/test_neuronpedia_moe.py`. |

---

## 5. Part 2 Plan Verification & Refinements

- **Adopted as upgraded:**
  1. **Chunked static S3-friendly bundle (`data/neuronpedia_moe_bundle/`):** `moe_index_48v.json` (~650 KB) for instant global search across all `6,144` expert-visits, all 6 `"Find Expert By Metric"` rankings, and the 48-layer looped diagram, plus lazy per-visit chunks `visits/v00.json..v47.json` (~40 KB each) so each Neuronpedia feature page fetches only 1 tiny static file.
  2. **All-48 S3 streaming (`stream_s3_atlas.py --all48-top-neurons`):** Stream top-10 positive & top-3 negative neuron explanations + scores + URLs in memory for all 48 visits into `data/raw/s3_atlas/all48_top_neurons.json` (resumable, `< 15 MB` on disk).
  3. **Free SoCLaaS 1-line summaries (`scripts/summarize_experts_soclaas.py`):** Use `deepseek-v4.1-flash` with `enable_thinking=False` (`-f` equivalent) via `$SOCLAAS_BASE_URL`, batching 24 experts per call (~256 calls, ~9–11 min respecting the 30 req/min project cap), with strict deterministic JSONL caching, automated hype/dash/length/grounding checks, and eye audit of `>= 30` random + spotlight summaries. Dormant/unscored experts (`6/6,144`) get a deterministic label (`"Dormant on this visit (no scored neurons)"`) without calling an LLM.
  4. **Exact upstream PR packaging (`webapp-focused/src/neuronpedia/` + `INTEGRATION.md`):**
     - `LoopedDiagramWithRouting.tsx`: exact upstream Neuronpedia 48-layer looped geometry (Prelude, 3 staggered passes with Bezier arrows, Coda) + 3-mode color toggle (`Explanation Score`, `Routing Spread`, `Active Experts`) + click-to-inspect any of 48 visits.
     - `MoeExpertExplorer.tsx`: HeadVis-aligned `"Find Expert By Metric"` (6 metrics + Top-N slider) + global cross-visit search across all 6,144 expert-visits + 48-visit selector + live `<MoeExpertCard />`.
     - `MoeExpertCard.tsx`: standalone zero-app-coupling drop-in for `feature-dashboard.tsx:402`, plus interactive **"Preview in Neuronpedia Feature Dashboard (`V35 E53 · U773`)"** dialog/preview showing exact placement above `Explanations`.
     - `INTEGRATION.md`: exact drop-in wiring for `hijohnnylin/neuronpedia` with zero GPU infra.
  5. **Strict verification & plant-one-fault check:** New `scripts/verify_neuronpedia_moe_bundle.py` (with automated plant-one-fault test), expanded `pytest`, expanded `lint-copy.mjs`, `vitest` unit tests, `npm run build`, and Playwright visual QA at `1440x900` & `1280x800` with high-res screenshot inspection.
