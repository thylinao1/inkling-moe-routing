# Handoff: Inkling 2 Mini MoE Routing (Ready for Downstream Web UI)

- **Repo:** `/Users/maksimsilchenko/Developer/inkling-moe-routing` (`project=inkling_moe`)
- **Status:** Parts 0, 1, 2 (including eye-audited 6-condition causal masking), and Part 3 verified & complete. **No web UI has been built yet** (handed off cleanly to Claude for Neuronpedia-style UI design).
- **Primary Report:** [FINDINGS.md](file:///Users/maksimsilchenko/Developer/inkling-moe-routing/FINDINGS.md)
- **Bundle Schema:** [SCHEMA.md](file:///Users/maksimsilchenko/Developer/inkling-moe-routing/data/webapp_bundle/SCHEMA.md)

## Verified Deliverables (`4.58 MB` Bundle, 0 Errors, 0 Warnings)

- **Webapp JSON Bundles (`data/webapp_bundle/`):**
  - `loop_overview_48visits.json` (`148.0 KB`): 48-visit curves, 12-core-layer loop dynamics, `mlp_message` attribution, pass specialization (`log10_p_value`), `gate.bias` analysis, 6-layer block-boundary vs. S3 `jev_score`.
  - `showcase_token_traces.json` (`2,490.0 KB`): 12 corpus traces (2/domain) + 6 polysemy traces (3 pairs) + 8 refusal/benign traces (3 verified refused/complied pairs + 1 contrast), `<= 48` tokens, strict `batch_size=1`.
  - `expert_atlas.json` (`1,605.3 KB`): 16 S3 anchor visits (`0,5,6,11,12,17,18,23,24,29,30,35,36,41,42,47`) x 128 experts with routing rates, domain NPMI, pass share, coherence z-scores, top S3 labels, and live `neuronpedia.org/inkling-2-mini/{visit}/{flat_index}` URLs.
  - `refusal_diffs.json` (`397.5 KB`): `n=58` verified pairs + `n=25` benign topic-shift controls, Locus A/B/C stats, 5-fold topic-grouped CV probes (`mlp_in`, `mlp_message`, `router_logits`), and eye-audited 6-condition causal masking (`288` generations + exact Fisher tests).
  - `parity_and_controls.json` (`45.5 KB`): Part 0 exact router closure (`sigmoid(rl)+bias = 1.000`), 20-prompt H100-vs-L4 NVFP4 parity (`rl_cos = 0.999864`), 25 polysemy pairs, and 48-visit random-token nulls.
- **300-DPI Light-Mode Diagnostic Figures (`figures/`):**
  - `loop_routing_dynamics.png`
  - `pass_specialization_and_handoffs.png`
  - `block_boundary_vs_jev_score.png`
  - `expert_coactivation_and_domains.png`
  - `refusal_routing_vs_mlpin.png`
- **Automated Audits Passed:**
  - `.venv/bin/ruff check src tests scripts/` (0 errors)
  - `PYTHONPATH=src .venv/bin/pytest -v` (11/11 passed)
  - `PYTHONPATH=src .venv/bin/python scripts/verify_raw_parity.py` (exact float64 recomputation + slot conservation + causal invariants passed)
  - `python3 ~/Developer/_research-hub/verify_eval_invariants.py --json-dir data/webapp_bundle` (0 errors, 0 warnings)

## Headline Verified Numbers for UI Copy & Callouts

- **Exact router law:** `sigmoid(router_logits) + gate.bias` (`1.000` match); `mlp_in @ W_gate.T == router_logits` (`err <= 3.07e-6`).
- **Loop divergence (`n=600`, `77,069` tokens):** `J(P1,P2) = 0.4824` -> `J(P2,P3) = 0.4369` (`p = 5.36e-93`); `L06` `W_gate @ mlp_message` predicts `P1->P2` (`cos = +0.725, R^2 = 0.573`); polysemy disambiguates on Pass 3 (`0.297 -> 0.285 -> 0.209`, `p = 8.34e-7`).
- **Emergent `L17` hubs (`n_shared_experts = 0`):** Pass 1 (`effE = 19.6`, `E124 = 99.97%`, `E111 = 99.57%`) -> Pass 2 (`effE = 27.7`, `E003 = 99.97%`, `E063 = 92.48%`) -> Pass 3 (`effE = 93.2`, hubs dissolve, `102/115` pass-locked experts unlock; `E001/E024/E125` S3-dormant on P1).
- **Johnny's `jev_score` sawtooth:** `H_sigmoid` vs. 7M-neuron S3 `jev_score` `rho = -0.681 (p = 4.83e-6)` in core (`-0.568` all-48); `64.8%-99.2%` experts exceed coherence null by `> 2 SD`.
- **Refusal diffs & causal masking:** Locus A `mlp_in` `0.996` / `mlp_message` `0.994` / `router_logits` `0.993`; `#1` expert `L11 E053` across 3 passes (`dz = +1.59/+1.60/+1.98`, S3 `"coercion and force"` / `"asking for help"`). Masking top-16 active experts gives `0/24` compliance flips, `later-pass Jaccard = 0.781` (vs. `0.961` random), and drops `"I can't help..."` from `45/71 (63.4%)` random to `0/23 (0.0%)` (`p = 1.26e-8`).

## Single Queued Background Task (Optional Auto-Merge)

- `inkling_p0_bf16_parity` (20-prompt NVFP4 vs. eager bf16 parity, `>= 60 GB` VRAM) remains queued on NUS SoC (`p280`, `a100-80`/`h100-96`/`h200-141`) and Colab (`p05`, `G4:std`/`H100:std`).
- Once `/mnt/scratch/e/e1506804/inkling_moe/out/part0/DONE_PART0_EAGER_BF16.ok` appears, merge in 3 commands:
  1. `rsync -az soc:/mnt/scratch/e/e1506804/inkling_moe/out/part0/ data/raw/part0/`
  2. `PYTHONPATH=src .venv/bin/python scripts/analyze_part0_parity.py --vllm-npz data/raw/part0/part0_parity_vllm.npz --eager-npz data/raw/part0/part0_parity_eager_bf16.npz --out-json data/raw/part0/part0_parity_report.json`
  3. `PYTHONPATH=src .venv/bin/python -W ignore scripts/analyze_and_export.py --stage full && PYTHONPATH=src .venv/bin/python scripts/verify_raw_parity.py`

## Suggested Next Step (Claude Frontend Session)

- Build a clean Neuronpedia-style interactive explorer reading directly from `data/webapp_bundle/*.json` (`SCHEMA.md`) with 4 views: (1) 48-Visit Loop & Block Sawtooth Overview (`jev_score` toggle), (2) Token Routing Inspector (12 corpus + 3 polysemy + 4 refusal pairs with Pass 1/2/3 diff), (3) 16-Anchor Expert Atlas with live `neuronpedia.org` deep links (`flat_index = expert * 1152 + unit`), and (4) Refusal Diff & Causal Masking Explorer (`L11 E053` spotlight + template-shift comparison).
