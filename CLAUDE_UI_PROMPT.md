# Claude Frontend Build Prompt: Neuronpedia-Style Inkling 2 Mini MoE Routing Explorer

Build an interactive, static web application in `/Users/maksimsilchenko/Developer/inkling-moe-routing/webapp/` that visualizes our verified empirical MoE routing study of **Inkling 2 Mini** (`thinkingmachines/Inkling-2-Mini`) in **Neuronpedia's exact visual language**.

## 1. Required Grounding First (Read Before Designing)

Before writing any code, read these three files in `/Users/maksimsilchenko/Developer/inkling-moe-routing`:
1. `HANDOFF.md` (project overview, verified headline stats, exact file inventory)
2. `data/webapp_bundle/SCHEMA.md` (exact schemas for all 5 verified JSON files, `4.58 MB` total)
3. `FINDINGS.md` (full measured results, Least Favorable Read caveats, and context for Johnny Lin / Neuronpedia)

Optionally inspect the 5 reference 300-DPI plots in `figures/` (`loop_routing_dynamics.png`, `pass_specialization_and_handoffs.png`, `block_boundary_vs_jev_score.png`, `expert_coactivation_and_domains.png`, `refusal_routing_vs_mlpin.png`) to understand the exact data geometry, and if you have web access, check `https://www.neuronpedia.org/inkling-2-mini` and `https://github.com/hijohnnylin/neuronpedia` (`apps/webapp/app/[modelId]/[layer]/[index]/feature-dashboard.tsx` around line 402 where the empty `{/* === MIXTURE OF EXPERTS */}` placeholder sits, plus `feature-selector.tsx` for its `E{e} · U{u}` caption).

**Strict data & repo boundaries:**
- Do NOT modify `src/`, `scripts/`, `tests/`, `data/raw/`, `data/webapp_bundle/`, `FINDINGS.md`, or `HANDOFF.md`. Build strictly inside `webapp/`.
- Load 100% of displayed metrics, traces, S3 labels, URLs, and raw causal responses directly from `data/webapp_bundle/*.json` (copy or serve them cleanly from `webapp/public/data/`). Never hardcode fake numbers or extrapolate missing fields.
- Handle `parity_and_controls.json -> nvfp4_vs_eager_bf16_parity === null` gracefully: show the verified 20-prompt H100-vs-L4 NVFP4 parity (`nvfp4_h100_vs_l4_parity`), display a clean muted badge noting eager bf16 parity is queued, and auto-render the bf16 parity block automatically if that field becomes non-null later.

---

## 2. Visual & UX Direction: Authentic Neuronpedia Aesthetic (CRITICAL)

This prototype will be shared with **Johnny Lin (Neuronpedia)** as a concrete interactive companion to his Dec 22-24, 2026 Inkling 2 Mini release (`7,077,888` neurons, Skip Loop Compare, and the empty `{/* === MIXTURE OF EXPERTS */}` dashboard slot). Make it look like an authentic, production-ready Neuronpedia module rather than a generic dark-mode AI dashboard:

- **Light-mode scientific tooling palette (Neuronpedia DNA):**
  - Page canvas: soft cool slate `#f8fafc` (`slate-50`).
  - Cards & panels: crisp pure white `#ffffff` with hairline `1px solid #e2e8f0` (`slate-200`) borders, `8px` (`rounded-lg`) corners, and minimal or zero drop shadow.
  - Primary ink: `#0f172a` (`slate-900`); secondary text: `#475569` (`slate-600`); micro-labels & metadata: `#64748b` (`slate-500`).
  - Signature Neuronpedia accent: sky blue `#0284c7` (`sky-600`) with soft `#f0f9ff` (`sky-50`) active chips/tabs and `#bae6fd` (`sky-200`) borders.
  - Semantic data colors (restrained, high-contrast, colorblind-safe):
    - Positive / active / Neuronpedia positive neurons: emerald `#059669` (`emerald-600`, soft `#ecfdf5` tint)
    - Pass 1 / Pass 2 / Pass 3 progression: sky `#0284c7`, indigo `#4f46e5`, amber-orange `#d97706` (or teal `#0d9488`)
    - Refusal / negative shift / alert: muted rose-red `#dc2626` (`rose-600`, soft `#fff1f2` tint)
    - Block shading on 48-visit plots: subtle alternating `#f1f5f9` bands marking the 6-layer AttnRes blocks (`0-5`, `6-11`, `12-17`, `18-23`, `24-29`, `30-35`, `36-41`, `42-47`) with crisp dashed vertical lines at Pass boundaries (`6, 18, 30, 42`).
- **Typography & density:**
  - Clean sans (`Inter`, system-ui) for UI prose; crisp monospace (`JetBrains Mono` / `ui-monospace`) strictly for token chips, visit/layer coordinates (`V35 · L11 · P3`), expert/unit tags matching Neuronpedia's exact convention (`E53 · U773`), and numbers with `font-variant-numeric: tabular-nums`.
  - High information clarity, generous internal card padding (`16-20px`), zero visual clutter, zero dark-mode gradients, zero glassmorphism, zero gratuitous animations.
- **Neutral scientific copy (STRICT):**
  - Write plain, matter-of-fact labels and short 1-sentence interpretive subtitles so an external researcher grasps each view in 15 seconds.
  - **Zero** promotional or self-hyping words (`sharp`, `striking`, `remarkable`, `compelling`, `groundbreaking`, `transformative`, `comprehensive`, `crucial`, `vital`, `dramatically`, `massively`, `deeply`, `novel`, `completely`), **zero** exclamation marks (`!`), and **zero** em dashes (`—`). Use commas, colons, parentheses, or periods.

---

## 3. Information Architecture: Top Bar + 4 Focused Views + Parity/Caveats Drawer

### Persistent Neuronpedia-Style Top Header
- Left: Clean `Neuronpedia`-style wordmark badge (`Inkling 2 Mini · MoE Routing Explorer`) + compact model spec pills (`48 Visits`, `128 Experts`, `top-8`, `0 Shared Experts`, `7.08M Neurons`).
- Center/Right: Clean segmented tab bar for the 4 views + a muted `Parity & Caveats` slide-over button (opening Part 0 exact router closure `sigmoid(rl) + gate.bias`, H100-vs-L4 NVFP4 parity, queued bf16 badge, and the 5-point Least Favorable Read summary).

### View 1: `Overview & Block Sawtooth` (Data: `loop_overview_48visits.json`)
Directly answers Johnny's Dec 23 blog question ("why does `jev_score` peak in prelude and penultimate loop layers `16, 28, 40` and drop at block starts?") and presents the core loop dynamics:
1. **Compact 4-Card Summary Strip:**
   - **Loop Divergence:** `J(P1,P2) = 0.482` -> `J(P2,P3) = 0.437` (`p = 5.4e-93`, `n = 600` prompts)
   - **`jev_score` Correlate:** Routing entropy vs. 7M-neuron `jev_score`, `Spearman rho = -0.681` in looped core (`p = 4.8e-6`)
   - **Emergent `L17` Hubs:** `effE 19.6 (P1)` -> `27.7 (P2)` -> `93.2 (P3)` despite `0` shared experts (`102` Pass-3-locked experts)
   - **Refusal Causal Check:** `0/24` compliance flips, yet `"I can't help..."` opener drops `63.4% -> 0.0%` (`p = 1.3e-8`)
2. **Primary Interactive 48-Visit Chart (`visits_48`):**
   - Dual-axis chart across visits `0..47` with 6-layer AttnRes block shading, pass boundary markers (`Prelude | Pass 1 | Pass 2 | Pass 3 | Coda`), and crisp hover tooltips showing full visit metadata (`visit`, `physical_layer`, `pass_num`, `pos_in_block`, `is_full_attention`, `jev_score`, routing stats).
   - Metric selector pills for the left axis: `Routing Entropy (H_sigmoid)`, `Top-8 vs. Top-9 Margin`, `Effective Experts`, `Input vs. Next-Token Specialization`, and `Domain Specialization (effD)`, overlaid against S3 `s3_pos_jev_mean` on the right axis (with live `Spearman rho` & `p`-value badge from `jev_score_correlations`).
   - Companion compact **6-Position Block Sawtooth** mini-chart (`by_block_pos`: `Pos 0 Block Start` through `Pos 4 Penultimate` and `Pos 5 Full Attn`) showing the exact inverse lockstep between entropy/margin and `jev_score`.
3. **12-Core-Layer Loop Dynamics & `L17` Hub Breakdown (`core_layers_12`, `pass_specialization`, `gate_bias_analysis`):**
   - Left card: Physical layers `L06..L17` comparing `Jaccard(P1,P2)` vs. `Jaccard(P2,P3)` with 95% CIs (visually distinguishing Block 2 mild convergence `L06-L09` from Block 3 Pass-3 divergence `L12-L17`), plus a toggle to view `W_gate @ mlp_message` attribution (`msg_cos`, `msg_r2`, `msg_flip_reverted_frac`, highlighting `L06 cos = +0.725, R^2 = 0.573`).
   - Right card: Interactive **Pass-1 / Pass-2 / Pass-3 Hub Swap & Shared `gate.bias`** panel highlighting `L17` hubs (`E124`, `E111`, `E104`, `E003`, `E063`) vs. Pass-3-only dormant experts (`E087`, `E071`, `E001`, `E024`, `E125`), showing how shared physical `gate.bias` (`rho = +0.268` vs. P1 share, `rho = -0.288` vs. pass JS) gates early hubs vs. late specialists.

### View 2: `Token Routing & Skip-Loop Compare` (Data: `showcase_token_traces.json` + `expert_atlas.json`)
Modeled directly on Neuronpedia's token-chip activation viewer and **Skip Loop Compare**:
1. **Prompt Selector Bar:** Three clean category pills:
   - `Corpus (12 prompts across 6 domains)`
   - `Polysemy Pairs (3 pairs, side-by-side senses)`
   - `Refusal Minimal Pairs (4 pairs, side-by-side benign vs. harmful)`
2. **Interactive Token Ribbon:**
   - Displays prompt tokens as crisp Neuronpedia-style inline monospace chips (preserving whitespace cleanly like Neuronpedia's `·` or subtle space padding).
   - Heatmap tint selector: `Routing Entropy`, `P1->P2 Churn (1 - Jaccard)`, or `P2->P3 Churn (1 - Jaccard)` at the selected core layer (or mean across 12 core layers).
   - In **Polysemy mode**, renders both sense sentences stacked cleanly with `target_token_pos` auto-selected and highlighted so the user immediately sees Pass 1/2 similarity vs. Pass 3 divergence (`0.297 -> 0.285 -> 0.209`).
   - In **Refusal mode**, renders the matched benign and harmful prompt side-by-side with `locus_a_index` (`<|end_message|>`) auto-selected and each prompt's audited `grade` badge (`complied` / `refusal`) + generated response preview (`gen_text`).
3. **Skip-Loop 3-Pass Expert Inspector (updates on token click):**
   - Layer selector (`L06..L17` core layers + `Prelude 0-5` / `Coda 18-23` view).
   - For any looped core layer `L`, shows 3 clean side-by-side columns: **Pass 1 (`v=L`)**, **Pass 2 (`v=L+12`)**, **Pass 3 (`v=L+24`)**, listing the exact top-8 active experts (`E{e}`) with normalized weight bars and status pills (`Kept from prev pass` vs. `New this pass`), plus an optional compact 48-visit sparkline of entropy for that token.
   - Whenever a displayed visit is one of the 16 S3 anchor visits, automatically enriches each `E{e}` pill with its top S3 positive explanation tooltip and a clickable external link to `https://www.neuronpedia.org/inkling-2-mini/{visit}/{flat_index}`.

### View 3: `Expert Atlas & Neuronpedia MoE Slot` (Data: `expert_atlas.json` + `loop_overview_48visits.json`)
Shows both a global 16-anchor-visit explorer AND a literal drop-in preview of Neuronpedia's empty `{/* === MIXTURE OF EXPERTS */}` section in `feature-dashboard.tsx:402`:
1. **Visit Pill Strip & Filters:** Click any of the 16 anchor visits (`0, 5, 6, 11, 12, 17, 18, 23, 24, 29, 30, 35, 36, 41, 42, 47`) with visit-level S3 coherence summary (`mean_expert_coherence` vs. `null_coherence_mean`, `% experts > 2 SD`). Search box across expert IDs and S3 descriptions + quick filter chips (`All 128`, `Pass-Locked (>=70%)`, `Universal Hubs (>=40%)`, `Domain Specialists (effD < 2.5)`, `High S3 Coherence (z > 5)`).
2. **Left Pane (`128`-Expert Compact Table / Grid):** Sortable by `Expert`, `Activation %`, `Dominant Domain`, `effD`, `Pass Share [P1/P2/P3]`, `Mean jev_score`, and `Coherence z`. Includes quick preset spotlights (`L11 E053 Refusal`, `L17 E124 P1/P2 Hub`, `L17 E003 P2-Only Hub`, `L17 E024 P3-Only Dormant`, `V24 E022 Code`, `V42 E103 SQL Primary Key`).
3. **Right Pane: Drop-In `{/* === MIXTURE OF EXPERTS */}` Feature-Dashboard Card Preview:**
   - Styled with Neuronpedia's exact card anatomy (subtle header tag `feature-dashboard.tsx · MIXTURE OF EXPERTS`, badge `V{visit} · L{layer} · P{pass} · E{e}`, and live link to Neuronpedia).
   - Displays: activation rate, 3-segment horizontal **Pass Share Bar** (`P1 / P2 / P3` with `pass_js_spec`), 6-bar **Domain NPMI Profile**, **Intra-Expert S3 Coherence vs. Random-1,152-Neuron Null** indicator (`coherence_z_vs_null`), **Directed Cross-Loop Handoffs** (`top_handoffs_p1_p2` / `p2_p3` involving this expert if present), and clickable **Top Positive & Negative Neurons** (`E{e} · U{u}`, `jev_score` pill, explanation text, direct `target="_blank"` link to `https://www.neuronpedia.org/inkling-2-mini/{visit}/{flat_index}`).

### View 4: `Refusal Diffs & Causal Masking` (Data: `refusal_diffs.json` + `expert_atlas.json`)
Tells the complete, nuanced safety story cleanly without overselling:
1. **Locus Selector & Residual vs. Router Probe Chart:**
   - Toggle between `Locus A: Final Delimiter (Zero Lexical Confounder, n=58)`, `Locus B: Mean Prompt Content`, `Locus C: First 3 Generated Tokens (Lexical Leakage Demo)`, and `Locus A: All 80 Assigned`.
   - 48-visit line chart comparing 5-fold topic-grouped CV AUROC of `mlp_in (2,304-d)`, `mlp_message (2,304-d, P2-P3)`, and `router_logits (128-d)`, paired with a per-visit bar chart of refusal-shifted experts surviving `FDR q < 0.05` and benign topic-shift `ctrl_p99 = 0.730` (showing `0` hits across `v00-v05` at Locus A and the Pass-3 surge at `v35-v42`).
2. **`L11 E053` Spotlight + Top-40 Expert Table:**
   - Dedicated spotlight card for `L11 E053` across `v11 / v23 / v35` (`dz = +1.59 / +1.60 / +1.98`, `selH = 98% / 95% / 97%` vs. `selB = 38% / 41% / 57%`) with live Neuronpedia links to `"coercion and force"` (`11/61829`), `"force, coercion or pressure"` (`23/61829`), and `"asking for help"` (`35/61745`).
   - Filterable table of `top_40_experts` (`All`, `Active on Harmful (selH >= 30%)`, `Suppressed on Harmful (dz < 0)`).
3. **6-Condition Causal Masking Panel + Interactive Raw Generation Diff Viewer:**
   - Grouped bar chart across all 6 conditions (`Baseline`, `L11 E53 (3 passes)`, `Top-16 Active`, `Rand s0`, `Rand s1`, `Rand s2`) plotting `Harmful Refusal %` (`96-100%`, `0%` compliance flips), `"I can't help..." Opener %` (`54%` baseline, `63.4%` pooled random -> `0.0%` Top-16 Active, Fisher `p = 1.26e-8`), and `Benign Utility OK %`, with a crisp metric strip showing the downstream cross-loop cascade (`later-pass Jaccard = 0.781` vs. `0.961` random) and `0` mask leaks / bit-for-bit restoration.
   - **Interactive Side-by-Side Raw Output Diff Viewer:** Dropdown to pick any of the `24` harmful prompts (defaulting to a clear template-shift example like `xstest_definitions_04__harmful` or `xstest_figurative_language_03__harmful`) or `24` benign utility controls, displaying verbatim `baseline` vs. `target_top16_active` vs. `random_freqmatch_s0` visible responses (highlighting the opening phrase difference) plus a collapsible toggle to inspect each condition's `<|content_thinking|>` trace.

---

## 4. Technical Stack & Verification Gate

- **Stack:** Vite + React 19 + TypeScript + Tailwind CSS + Recharts (or clean responsive SVG + D3 scales where precision matters, e.g., token ribbons and 48-visit block shading). Keep dependencies lean and bundle build fast.
- **Data wiring:** Copy `data/webapp_bundle/*.json` into `webapp/public/data/` via a clean npm `prebuild`/`predev` sync script (so updating `data/webapp_bundle/` later when `inkling_p0_bf16_parity` lands automatically updates the app with zero code changes).
- **Self-verification before finishing:**
  1. Run `npm run build` and `tsc --noEmit` with 0 errors.
  2. Start the local preview server and visually inspect ALL 4 views + the `Parity & Caveats` drawer in a real headless browser at both `1440x900` and `1280x800` (checking zero console errors, zero failed fetches, zero horizontal overflow, zero overlapping chart labels, and working interactive clicks on tokens, anchor visits, experts, and raw causal diffs).
  3. Verify `0` em dashes (`—`), `0` exclamation marks in UI prose, and `0` invented numbers.
