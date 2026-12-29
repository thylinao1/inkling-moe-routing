# Handoff: Inkling 2 Mini — Zero-GPU-Infra Neuronpedia MoE PR Package

- **Updated:** `2026-12-29 10:15 +08`
- **Repo / Branch:** `/Users/maksimsilchenko/Developer/inkling-moe-routing` (`main`, leaving `webapp/` on `:4183` untouched)
- **Primary Reports:** [HANDOFF-AUDIT.md](file:///Users/maksimsilchenko/Developer/inkling-moe-routing/HANDOFF-AUDIT.md) · [FINDINGS.md](file:///Users/maksimsilchenko/Developer/inkling-moe-routing/FINDINGS.md) · [INTEGRATION.md](file:///Users/maksimsilchenko/Developer/inkling-moe-routing/webapp-focused/INTEGRATION.md)
- **Live Local Previews:**
  - `http://localhost:4184/` — Upgraded Zero-GPU-Infra Neuronpedia PR showcase (`webapp-focused/dist/`, verified via Playwright at `1440x900` and `1280x800`).
  - `http://localhost:4183/` — Full 4-view research dashboard (`webapp/`, untouched).

## Verified Deliverables (`MEASURED`, Zero New GPU Infra)

1. **Part 1 Audit & Fixes (`HANDOFF-AUDIT.md`):**
   - Fixed 5 dormant-expert placeholder coherence leaks (`-92.26 / -89.22 SD` -> `null`) in `scripts/stream_s3_atlas.py` & `data/raw/s3_atlas/anchor_expert_semantics.json`.
   - Fixed inactive-expert fake `"prose"` domain tags (`41/6,144` -> `null`), position-0 prompt-prefix token confounder (`6` slots), `synthetic_nhop_lookup` boilerplate confounder (`26` slots), and universal-hub dominance in co-firing/handoffs (`P(j|i) * log2(lift)` with `count >= 25, cond >= 0.05, lift >= 1.2`).
   - Aligned 48-visit diagram scores to upstream `hijohnnylin/neuronpedia` `INKLING_LAYER_SCORES` (pooled pos+neg `jev_score`, `max abs diff = 0.00050`, core `Spearman rho = -0.6903`).
   - Fixed `webapp-focused` stale filter bug, single-neuron subtitle mislabeling (`V35 E2` -> `"Code syntax and function definition tokens"`), per-expert rescaled topic bars, bag-of-words diff (upgraded to LCS), and hardcoded `localhost:4183` link.
2. **All-48-Visit Static MoE Bundle (`data/neuronpedia_moe_bundle/`):**
   - Streamed all 48 visits' top-10 pos & top-3 neg Neuronpedia labels in memory (`data/raw/s3_atlas/all48_top_neurons.json`, `12.85 MB`, 100% explanation-ID match).
   - Generated & eye-audited all `6,144` 1-line plain-English summaries via free SoCLaaS `deepseek-v4.1-flash` (`data/raw/s3_atlas/expert_summaries_all48.jsonl`; `6` S3-dormant experts deterministically labeled).
   - Built chunked bundle (`scripts/build_neuronpedia_moe_bundle.py`): `moe_index_48v.json` (`514 KB` gzip / `1.89 MB` raw) + `visits/v00..v47.json` (`~80 KB` gzip / `~404 KB` raw each).
   - Kept `data/webapp_bundle/` (`< 5 MB`, now including completed eager `bf16` parity) verified (`scripts/verify_raw_parity.py`), while leaving `webapp/` on `:4183` untouched.
3. **Drop-In Neuronpedia PR Modules (`webapp-focused/src/neuronpedia/`):**
   - `LoopedDiagramWithRouting.tsx`: upstream 48-layer looped geometry + Bezier arrows + 3-mode color toggle (`Explanation Score`, `Routing Spread`, `Active Experts`) + click-to-inspect all 48 visits.
   - `MoeExpertExplorer.tsx`: HeadVis-style `Find Expert By Metric` (6 metrics + Top-N), global cross-visit search across all `6,144` expert-visits, and all-48-visit master-detail explorer.
   - `MoeExpertCard.tsx` + `FeatureDashboardPreview.tsx`: standalone card targeting `feature-dashboard.tsx:402` (`{/* === MIXTURE OF EXPERTS */}`) with interactive Neuronpedia dashboard preview modal.
   - `INTEGRATION.md`: exact drop-in wiring for `hijohnnylin/neuronpedia` with zero GPU or DB changes.

## Automated Verification Gates (`MEASURED` — All Passed)

- `.venv/bin/ruff check src tests scripts/` — `0` errors.
- `PYTHONPATH=src .venv/bin/pytest -q` — `15/15` passed (including order-invariant parity regression test).
- `PYTHONPATH=src .venv/bin/python scripts/verify_raw_parity.py` — all 5 bundles exact parity passed, including NVFP4 vs. eager `bf16` (`cos = 0.999854`, `top-8 overlap = 0.9775`, `top-1 match = 0.9721` / `0.9743` selection).
- `PYTHONPATH=src .venv/bin/python scripts/verify_neuronpedia_moe_bundle.py --plant-fault-check` — `6,144` summaries, `42,966` Neuronpedia URLs, `460,716` finite floats, `max upstream diff = 0.00050`, `4/4` injected faults caught.
- `python3 ~/Developer/_research-hub/verify_eval_invariants.py --json-dir data/webapp_bundle --json-dir data/neuronpedia_moe_bundle` — `0` errors, `0` warnings.
- `webapp-focused`: `npm run typecheck`, `npm run lint:copy` (`16` files clean), `npm test` (`5/5` Vitest), `npm run build`, and `npm run verify` (Playwright `1440x900` & `1280x800`: `0px` overflow, `0` console/page/network errors, `Notes & Checks` bf16 metrics verified).

## Remaining Items (Zero Compute Pending — Operator-Gated Only)

- **All GPU jobs complete:** `inkling_p0_bf16_parity` finished (`2026-12-29 06:12 SGT`, Colab RTX PRO 6000 Blackwell 96 GB), merged into `data/raw/part0/part0_parity_report.json`, `data/webapp_bundle/parity_and_controls.json`, and `webapp-focused` `Notes & Checks`.
- **External PR / Outreach (Operator-Gated):** No remote push, email send, or GitHub PR opened; ready for Maksim's review before opening against `hijohnnylin/neuronpedia`.
